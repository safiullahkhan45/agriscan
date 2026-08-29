"""
Quality audit for the merged dataset at data/raw/<class>/.

Checks per image:
  - Corruption (PIL cannot open)
  - Resolution (flags < 150x150)
  - File size (flags < 40 KB)
  - Aspect ratio (flags > 5:1 in either direction)
  - Color mode (flags non-RGB)
  - Near-duplicates within each class (average_hash, hamming <= 8)

Usage:
    python audit.py

Output:
  - Live progress to stdout
  - Full report saved to data/audit_report.txt
"""

import sys
import statistics
from pathlib import Path
from collections import defaultdict

from PIL import Image
import imagehash

# ── Config ───────────────────────────────────────────────────────────────────
DATA_ROOT        = Path(__file__).parent / "data" / "raw"
REPORT_PATH      = Path(__file__).parent / "data" / "audit_report_v3.txt"

VALID_EXTS       = {".jpg", ".jpeg", ".png"}
MIN_RES_FLAG     = (150, 150)
MIN_SIZE_FLAG    = 40 * 1024        # 40 KB
MAX_ASPECT_RATIO = 5.0
PHASH_THRESHOLD  = 5                # average_hash hamming distance


# ── Helpers ──────────────────────────────────────────────────────────────────

def aspect_ratio(w, h):
    if h == 0:
        return float("inf")
    r = w / h
    return max(r, 1 / r)           # always >= 1


def res_stats(resolutions):
    if not resolutions:
        return None
    widths  = [r[0] for r in resolutions]
    heights = [r[1] for r in resolutions]
    return {
        "min_w": min(widths),   "max_w": max(widths),
        "min_h": min(heights),  "max_h": max(heights),
        "med_w": int(statistics.median(widths)),
        "med_h": int(statistics.median(heights)),
    }


def size_stats(sizes):
    if not sizes:
        return None
    kb = [s / 1024 for s in sizes]
    return {
        "min_kb":    min(kb),
        "max_kb":    max(kb),
        "median_kb": statistics.median(kb),
    }


# ── Per-class scanner ────────────────────────────────────────────────────────

def scan_class(cls_dir: Path) -> dict:
    result = {
        "class":             cls_dir.name,
        "total":             0,
        "formats":           defaultdict(int),
        "corrupt":           [],       # [(Path, error_str)]
        "resolutions":       [],       # [(w, h)]
        "low_res_flags":     [],       # [(Path, w, h)]
        "sizes_bytes":       [],       # [int]
        "small_size_flags":  [],       # [(Path, bytes)]
        "aspect_outliers":   [],       # [(Path, ratio, w, h)]
        "color_mode_flags":  [],       # [(Path, mode)]
        "hashes":            [],       # [(Path, hash)]
        "dupe_pairs":        [],       # [(Path, Path, dist)]
    }

    files = sorted(
        f for f in cls_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_EXTS
    )
    result["total"] = len(files)
    print(f"  Scanning {len(files)} files", end="", flush=True)

    for i, fpath in enumerate(files):
        if (i + 1) % 100 == 0:
            print(f" {i+1}", end="", flush=True)

        ext = fpath.suffix.lower().lstrip(".")
        result["formats"][ext] += 1

        size = fpath.stat().st_size
        result["sizes_bytes"].append(size)
        if ext in {"jpg", "jpeg"} and size < MIN_SIZE_FLAG:
            result["small_size_flags"].append((fpath, size))

        # Corruption check
        try:
            with Image.open(fpath) as img:
                img.verify()
        except Exception as e:
            result["corrupt"].append((fpath, str(e)))
            continue

        # Detailed checks (second open needed after verify)
        try:
            with Image.open(fpath) as img:
                w, h   = img.size
                mode   = img.mode

                result["resolutions"].append((w, h))

                if w < MIN_RES_FLAG[0] or h < MIN_RES_FLAG[1]:
                    result["low_res_flags"].append((fpath, w, h))

                ar = aspect_ratio(w, h)
                if ar > MAX_ASPECT_RATIO:
                    result["aspect_outliers"].append((fpath, ar, w, h))

                if mode != "RGB":
                    result["color_mode_flags"].append((fpath, mode))

                ph = imagehash.average_hash(img)
                result["hashes"].append((fpath, ph))

        except Exception as e:
            result["corrupt"].append((fpath, f"re-open failed: {e}"))

    print(" done")

    # Near-duplicate detection (O(n²) within class)
    hashes = result["hashes"]
    n = len(hashes)
    print(f"    Checking {n} hashes for near-duplicates", end="", flush=True)
    seen = set()
    for i in range(n):
        for j in range(i + 1, n):
            dist = hashes[i][1] - hashes[j][1]
            if dist <= PHASH_THRESHOLD:
                key = frozenset((i, j))
                if key not in seen:
                    seen.add(key)
                    result["dupe_pairs"].append((hashes[i][0], hashes[j][0], dist))
    print(f" — {len(result['dupe_pairs'])} pairs found")

    return result


# ── Report builder ───────────────────────────────────────────────────────────

def build_report(all_results: dict) -> list[str]:
    lines = []

    def w(text=""):
        lines.append(text)
        print(text)

    # Build deletion set first (needed for post-cleanup counts)
    to_delete: dict[str, list[str]] = {}   # path_str -> [reason, ...]

    def flag(path: Path, reason: str):
        key = str(path)
        to_delete.setdefault(key, []).append(reason)

    for cls, r in all_results.items():
        for (p, err) in r["corrupt"]:
            flag(p, f"CORRUPT: {err}")
        for (p, sz) in r["small_size_flags"]:
            flag(p, f"SMALL_FILE: {sz/1024:.1f} KB < 40 KB")
        for (p, pw, ph) in r["low_res_flags"]:
            flag(p, f"LOW_RES: {pw}x{ph} < 150x150")
        for (p, ar, pw, ph) in r["aspect_outliers"]:
            flag(p, f"ASPECT_OUTLIER: {ar:.1f}:1 ({pw}x{ph})")
        for (p, mode) in r["color_mode_flags"]:
            flag(p, f"COLOR_MODE: {mode} (expected RGB)")
        # For dupes keep first in pair, flag second
        for (p1, p2, dist) in r["dupe_pairs"]:
            flag(p2, f"NEAR_DUPE: hamming_dist={dist} with {p1.name}")

    # ── Per-class detail ──────────────────────────────────────────────────────
    w("=" * 70)
    w("AGRISCAN DATASET QUALITY AUDIT REPORT")
    w("=" * 70)
    w()

    class_counts_before = {}
    class_counts_after  = {}

    for cls, r in all_results.items():
        w("─" * 70)
        w(f"CLASS: {cls.upper()}")
        w("─" * 70)
        w(f"  Total images         : {r['total']}")

        fmt_parts = ", ".join(
            f"{ext.upper()} = {cnt}"
            for ext, cnt in sorted(r["formats"].items())
        )
        w(f"  Format breakdown     : {fmt_parts}")

        rs = res_stats(r["resolutions"])
        if rs:
            w(f"  Resolution (valid images):")
            w(f"    min    = {rs['min_w']}x{rs['min_h']}")
            w(f"    max    = {rs['max_w']}x{rs['max_h']}")
            w(f"    median = {rs['med_w']}x{rs['med_h']}")
        else:
            w("  Resolution           : N/A")

        ss = size_stats(r["sizes_bytes"])
        if ss:
            w(f"  File size:")
            w(f"    min    = {ss['min_kb']:.1f} KB")
            w(f"    max    = {ss['max_kb']:.1f} KB")
            w(f"    median = {ss['median_kb']:.1f} KB")

        w()
        w(f"  Corrupt images                  : {len(r['corrupt'])}")
        for (p, err) in r["corrupt"]:
            w(f"    !! {p}")
            w(f"       reason: {err}")

        w(f"  Low resolution (<150x150)       : {len(r['low_res_flags'])}")
        for (p, pw, ph) in r["low_res_flags"]:
            w(f"    !! {p}  [{pw}x{ph}]")

        w(f"  Small file (<40 KB)             : {len(r['small_size_flags'])}")
        for (p, sz) in r["small_size_flags"]:
            w(f"    !! {p}  [{sz/1024:.1f} KB]")

        w(f"  Aspect ratio outliers (>{MAX_ASPECT_RATIO}:1)   : {len(r['aspect_outliers'])}")
        for (p, ar, pw, ph) in r["aspect_outliers"]:
            w(f"    !! {p}  [{ar:.2f}:1  {pw}x{ph}]")

        w(f"  Color mode issues               : {len(r['color_mode_flags'])}")
        for (p, mode) in r["color_mode_flags"]:
            w(f"    !! {p}  [{mode}]")

        w(f"  Near-duplicate pairs (dist<={PHASH_THRESHOLD})  : {len(r['dupe_pairs'])}")
        for (p1, p2, dist) in r["dupe_pairs"]:
            w(f"    ~~ KEEP  {p1.name}")
            w(f"       DROP  {p2.name}  [dist={dist}]")

        cls_del = sum(
            1 for ps in to_delete
            if Path(ps).parent.name == cls
        )
        class_counts_before[cls] = r["total"]
        class_counts_after[cls]  = r["total"] - cls_del
        w()

    # ── Deletion recommendations ──────────────────────────────────────────────
    w("=" * 70)
    w("DELETION RECOMMENDATIONS")
    w("=" * 70)
    w(f"Total files flagged for deletion: {len(to_delete)}")
    w()

    by_class: dict[str, list] = defaultdict(list)
    for path_str, reasons in sorted(to_delete.items()):
        cls = Path(path_str).parent.name
        by_class[cls].append((path_str, reasons))

    for cls in sorted(by_class.keys()):
        entries = by_class[cls]
        w(f"  [{cls}]  — {len(entries)} files")
        for path_str, reasons in entries:
            for reason in reasons:
                w(f"    DELETE  {Path(path_str).name}  — {reason}")
        w()

    # ── Post-cleanup counts ───────────────────────────────────────────────────
    w("=" * 70)
    w("POST-CLEANUP IMAGE COUNTS")
    w("=" * 70)
    total_before = total_after = 0
    for cls in sorted(class_counts_before.keys()):
        before  = class_counts_before[cls]
        after   = class_counts_after[cls]
        removed = before - after
        under   = "  *** UNDERREPRESENTED (<150)" if after < 150 else ""
        w(f"  {cls:<25}  {before:>4} → {after:>4}  (-{removed}){under}")
        total_before += before
        total_after  += after
    w(f"  {'TOTAL':<25}  {total_before:>4} → {total_after:>4}  (-{total_before - total_after})")
    w()

    # ── Class balance assessment ──────────────────────────────────────────────
    w("=" * 70)
    w("CLASS BALANCE ASSESSMENT")
    w("=" * 70)
    counts = class_counts_after
    max_cls = max(counts, key=counts.get)
    min_cls = min(counts, key=counts.get)
    ratio   = counts[max_cls] / max(counts[min_cls], 1)
    w(f"  Largest class  : {max_cls} ({counts[max_cls]} images)")
    w(f"  Smallest class : {min_cls} ({counts[min_cls]} images)")
    w(f"  Imbalance ratio: {ratio:.2f}x")
    w()
    for cls, cnt in sorted(counts.items(), key=lambda x: x[1]):
        bar   = "#" * (cnt // 10)
        under = "  *** UNDERREPRESENTED" if cnt < 150 else ""
        w(f"  {cls:<25} {cnt:>4}  {bar}{under}")
    w()
    if ratio > 2.0:
        w("  WARNING: imbalance ratio > 2x.")
        w("  Recommendation: use augmentation or weighted loss (torch class_weight)")
        w("  for underrepresented classes before training.")
    else:
        w("  Classes are reasonably balanced.")
    w()
    w("=" * 70)
    w("END OF REPORT")
    w("=" * 70)

    return lines


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    classes = sorted(d for d in DATA_ROOT.iterdir() if d.is_dir())
    if not classes:
        print(f"ERROR: No class folders found under {DATA_ROOT}")
        sys.exit(1)

    print(f"Dataset root : {DATA_ROOT}")
    print(f"Classes      : {[c.name for c in classes]}")
    print()

    all_results = {}
    for cls_dir in classes:
        print(f"[{cls_dir.name}]")
        all_results[cls_dir.name] = scan_class(cls_dir)
        print()

    print()
    lines = build_report(all_results)

    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nReport saved → {REPORT_PATH}")


if __name__ == "__main__":
    main()
