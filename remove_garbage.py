import hashlib
from pathlib import Path
from PIL import Image
import numpy as np

folder = Path("data/raw/mendeley_cotton/Bacterial_Blight")
images = list(folder.glob("*.jpg")) + list(folder.glob("*.png"))

# Group images by file size first (fast pre-filter)
# Then compare pixel content for same-size images
size_groups = {}
for img_path in images:
    size = img_path.stat().st_size
    size_groups.setdefault(size, []).append(img_path)

duplicates = []
for size, paths in size_groups.items():
    if len(paths) < 2:
        continue
    # Same file size — check if actually identical
    hashes = {}
    for path in paths:
        with open(path, 'rb') as f:
            h = hashlib.md5(f.read()).hexdigest()
        if h in hashes:
            duplicates.append(path)  # mark second occurrence
        else:
            hashes[h] = path

print(f"Exact duplicates found: {len(duplicates)}")
for d in duplicates:
    print(f"  {d.name}")