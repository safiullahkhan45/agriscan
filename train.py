# =============================================================================
# HOW TO RUN THIS ON GOOGLE COLAB — READ BEFORE STARTING
# =============================================================================
#
# STEP 1 — Prepare the dataset zip (on your local machine):
#   cd agriscan/data
#   zip -r cotton_dataset.zip raw/
#   # Result: cotton_dataset.zip containing raw/bacterial_blight/, raw/healthy/, etc.
#
# STEP 2 — Upload to Google Drive:
#   Drag cotton_dataset.zip into your Google Drive root (or any folder you prefer).
#
# STEP 3 — In Colab, run these setup cells BEFORE this script:
#
#   Cell A — Mount Drive:
#     from google.colab import drive
#     drive.mount('/content/drive')
#
#   Cell B — Extract dataset:
#     !unzip -q /content/drive/MyDrive/cotton_dataset.zip -d /content/
#     # Creates /content/raw/ with 5 class subfolders
#
#   Cell C — Install dependencies:
#     !pip install -q timm scikit-learn tqdm
#
# STEP 4 — Upload this script to Colab, then run:
#     !python train.py
#
# STEP 5 — Outputs written to the current working directory:
#     best_model.pth      — best checkpoint (by val F1)
#     training_log.csv    — per-epoch metrics
#
# OPTIONAL — Save outputs back to Drive:
#     !cp best_model.pth /content/drive/MyDrive/
#     !cp training_log.csv /content/drive/MyDrive/
#
# NOTE — Set DATA_DIR in Config below if your dataset lives elsewhere.
# =============================================================================

import csv
import os
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    classification_report,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from tqdm import tqdm
from PIL import Image


# =============================================================================
# CONFIG
# =============================================================================

class Config:
    # --- Paths ---
    DATA_DIR        = "/content/raw"      # update if dataset is elsewhere
    CHECKPOINT_PATH = "best_model.pth"
    LOG_PATH        = "training_log.csv"

    # --- Dataset ---
    CLASSES = [
        "bacterial_blight",
        "healthy",
        "herbicide_damage",
        "leaf_curl_virus",
        "leaf_reddening",
    ]
    NUM_CLASSES = len(CLASSES)
    IMG_SIZE    = 224
    SEED        = 42

    # --- Split ---
    TRAIN_RATIO = 0.70
    VAL_RATIO   = 0.15
    # test = remaining 0.15

    # --- DataLoader ---
    BATCH_SIZE  = 32
    NUM_WORKERS = 2   # set to 0 if DataLoader worker errors appear on Colab

    # --- Phase 1: frozen backbone ---
    P1_EPOCHS = 10
    P1_LR     = 1e-3

    # --- Phase 2: full fine-tune ---
    P2_EPOCHS = 20
    P2_LR     = 1e-4

    # --- ImageNet normalisation ---
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD  = [0.229, 0.224, 0.225]


# =============================================================================
# REPRODUCIBILITY
# =============================================================================

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# TRANSFORMS
# =============================================================================

def get_transforms(phase: str, cfg: Config) -> transforms.Compose:
    """Return the transform pipeline for train, val, or test."""
    normalise = transforms.Normalize(cfg.IMAGENET_MEAN, cfg.IMAGENET_STD)

    if phase == "train":
        return transforms.Compose([
            transforms.RandomResizedCrop(cfg.IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(30),
            transforms.ColorJitter(
                brightness=0.3, contrast=0.3, saturation=0.3
            ),
            transforms.ToTensor(),
            normalise,
        ])

    # val and test share the same deterministic pipeline
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(cfg.IMG_SIZE),
        transforms.ToTensor(),
        normalise,
    ])


# =============================================================================
# DATASET
# =============================================================================

class CottonDataset(Dataset):
    """Flat list of (path, label) pairs with an optional transform."""

    def __init__(
        self,
        image_paths: list[Path],
        labels: list[int],
        transform: transforms.Compose,
    ) -> None:
        self.image_paths = image_paths
        self.labels      = labels
        self.transform   = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        return self.transform(img), self.labels[idx]


# =============================================================================
# DATA LOADING & SPLITTING
# =============================================================================

def collect_image_paths(data_dir: str, cfg: Config) -> tuple[list, list]:
    """Walk data_dir/<class>/ and return parallel (path, label_int) lists."""
    paths, labels = [], []
    data_root = Path(data_dir)

    for label_idx, cls_name in enumerate(cfg.CLASSES):
        cls_dir = data_root / cls_name
        if not cls_dir.is_dir():
            raise FileNotFoundError(
                f"Class folder not found: {cls_dir}\n"
                f"Expected structure: {data_dir}/<class_name>/<images>"
            )
        found = sorted(
            p for p in cls_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        paths.extend(found)
        labels.extend([label_idx] * len(found))
        print(f"  {cls_name:<25} {len(found):>4} images")

    return paths, labels


def build_dataloaders(cfg: Config) -> tuple[DataLoader, DataLoader, DataLoader, list]:
    """
    Collect all image paths, stratified-split into train/val/test,
    build a WeightedRandomSampler for the training set, and return
    three DataLoaders plus the per-class sample counts for the training set.
    """
    print("\nLoading dataset...")
    all_paths, all_labels = collect_image_paths(cfg.DATA_DIR, cfg)
    print(f"  Total: {len(all_paths)} images across {cfg.NUM_CLASSES} classes\n")

    # Stratified split: train | (val + test)
    train_paths, tmp_paths, train_labels, tmp_labels = train_test_split(
        all_paths, all_labels,
        test_size=(1.0 - cfg.TRAIN_RATIO),
        stratify=all_labels,
        random_state=cfg.SEED,
    )

    # Split the held-out portion evenly between val and test
    val_ratio_adjusted = cfg.VAL_RATIO / (1.0 - cfg.TRAIN_RATIO)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        tmp_paths, tmp_labels,
        test_size=0.5,
        stratify=tmp_labels,
        random_state=cfg.SEED,
    )

    print("Split sizes:")
    print(f"  train : {len(train_paths)}")
    print(f"  val   : {len(val_paths)}")
    print(f"  test  : {len(test_paths)}\n")

    # Weighted sampler: each sample's weight = 1 / class_count in train set
    train_class_counts = Counter(train_labels)
    sample_weights = [
        1.0 / train_class_counts[lbl] for lbl in train_labels
    ]
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_ds = CottonDataset(train_paths, train_labels, get_transforms("train", cfg))
    val_ds   = CottonDataset(val_paths,   val_labels,   get_transforms("val",   cfg))
    test_ds  = CottonDataset(test_paths,  test_labels,  get_transforms("test",  cfg))

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.BATCH_SIZE,
        sampler=sampler,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.BATCH_SIZE,
        shuffle=False,
        num_workers=cfg.NUM_WORKERS,
        pin_memory=True,
    )

    return train_loader, val_loader, test_loader, train_class_counts


# =============================================================================
# MODEL
# =============================================================================

def build_model(cfg: Config, device: torch.device) -> nn.Module:
    """Create EfficientNetB0 with a fresh classification head for NUM_CLASSES."""
    model = timm.create_model(
        "efficientnet_b0",
        pretrained=True,
        num_classes=cfg.NUM_CLASSES,
    )
    return model.to(device)


def freeze_backbone(model: nn.Module) -> None:
    """Freeze all parameters except the classifier head."""
    for param in model.parameters():
        param.requires_grad = False
    for param in model.classifier.parameters():
        param.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze every parameter for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# =============================================================================
# LOSS
# =============================================================================

def build_criterion(
    train_class_counts: Counter,
    cfg: Config,
    device: torch.device,
) -> nn.CrossEntropyLoss:
    """
    CrossEntropyLoss with class weights inversely proportional to frequency.
    weight[i] = total_train / (num_classes * count[i])
    """
    total = sum(train_class_counts.values())
    weights = torch.tensor(
        [
            total / (cfg.NUM_CLASSES * train_class_counts[i])
            for i in range(cfg.NUM_CLASSES)
        ],
        dtype=torch.float32,
        device=device,
    )
    return nn.CrossEntropyLoss(weight=weights)


# =============================================================================
# TRAIN / EVALUATE
# =============================================================================

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> float:
    """Run one training epoch; return mean loss."""
    model.train()
    running_loss = 0.0

    bar = tqdm(loader, desc=f"  Epoch {epoch}/{total_epochs} [train]", leave=False)
    for images, labels in bar:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        logits = model(images)
        loss   = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        bar.set_postfix(loss=f"{loss.item():.4f}")

    return running_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    phase: str = "val",
) -> tuple[float, float, float]:
    """Evaluate model; return (loss, accuracy, macro-F1)."""
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    bar = tqdm(loader, desc=f"           [{phase}] ", leave=False)
    for images, labels in bar:
        images, labels = images.to(device), labels.to(device)

        logits = model(images)
        loss   = criterion(logits, labels)
        running_loss += loss.item() * images.size(0)

        preds = logits.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(loader.dataset)
    accuracy = np.mean(np.array(all_preds) == np.array(all_labels))
    f1       = f1_score(all_labels, all_preds, average="macro", zero_division=0)

    return avg_loss, float(accuracy), float(f1)


# =============================================================================
# TRAINING PHASE RUNNER
# =============================================================================

def run_phase(
    phase_name: str,
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    scheduler,                          # can be None
    num_epochs: int,
    device: torch.device,
    cfg: Config,
    best_val_f1: float,
    log_rows: list,
) -> float:
    """
    Run one training phase (frozen head or full fine-tune).
    Updates log_rows in-place and saves checkpoint when val F1 improves.
    Returns the updated best_val_f1.
    """
    print(f"\n{'='*60}")
    print(f"  {phase_name}")
    print(f"  Trainable params: {count_trainable_params(model):,}")
    print(f"{'='*60}")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_loss               = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, num_epochs)
        val_loss, val_acc, val_f1 = evaluate(model, val_loader, criterion, device, "val")

        elapsed = time.time() - t0
        print(
            f"  Epoch {epoch:>2}/{num_epochs} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_acc:.4f} | "
            f"val_f1={val_f1:.4f} | "
            f"{elapsed:.1f}s"
        )

        if scheduler is not None:
            scheduler.step()

        log_rows.append({
            "phase":        phase_name,
            "epoch":        epoch,
            "train_loss":   round(train_loss, 6),
            "val_loss":     round(val_loss,   6),
            "val_accuracy": round(val_acc,    6),
            "val_f1":       round(val_f1,     6),
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), cfg.CHECKPOINT_PATH)
            print(f"  *** New best saved → {cfg.CHECKPOINT_PATH}  (val_f1={val_f1:.4f})")

    return best_val_f1


# =============================================================================
# TEST EVALUATION & REPORTING
# =============================================================================

@torch.no_grad()
def test_and_report(
    model: nn.Module,
    test_loader: DataLoader,
    criterion: nn.Module,
    cfg: Config,
    device: torch.device,
) -> None:
    """Load best checkpoint, evaluate on test set, print confusion matrix."""
    print(f"\n{'='*60}")
    print("  TEST SET EVALUATION")
    print(f"{'='*60}")

    model.load_state_dict(torch.load(cfg.CHECKPOINT_PATH, map_location=device))
    test_loss, test_acc, test_f1 = evaluate(model, test_loader, criterion, device, "test")

    print(f"\n  Test loss     : {test_loss:.4f}")
    print(f"  Test accuracy : {test_acc:.4f}  ({test_acc*100:.2f}%)")
    print(f"  Test F1 (macro): {test_f1:.4f}")

    # Collect all predictions for confusion matrix
    all_preds, all_labels = [], []
    model.eval()
    for images, labels in test_loader:
        images = images.to(device)
        preds  = model(images).argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.numpy())

    print(f"\n  Classification Report:")
    print(classification_report(
        all_labels, all_preds,
        target_names=cfg.CLASSES,
        digits=4,
    ))

    cm = confusion_matrix(all_labels, all_preds)
    print("  Confusion Matrix (rows=actual, cols=predicted):")

    # Header row
    col_w = 14
    header = " " * col_w + "".join(f"{c[:12]:>{col_w}}" for c in cfg.CLASSES)
    print(f"  {header}")
    print(f"  {'-' * (col_w * (cfg.NUM_CLASSES + 1))}")
    for i, row in enumerate(cm):
        row_str = "".join(f"{v:>{col_w}}" for v in row)
        print(f"  {cfg.CLASSES[i][:12]:<{col_w}}{row_str}")


# =============================================================================
# LOGGING
# =============================================================================

def save_training_log(log_rows: list, cfg: Config) -> None:
    fieldnames = ["phase", "epoch", "train_loss", "val_loss", "val_accuracy", "val_f1"]
    with open(cfg.LOG_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(log_rows)
    print(f"\n  Training log saved → {cfg.LOG_PATH}")


# =============================================================================
# MAIN
# =============================================================================

def main() -> None:
    cfg    = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    set_seed(cfg.SEED)

    # ── Data ──────────────────────────────────────────────────────────────────
    train_loader, val_loader, test_loader, train_class_counts = build_dataloaders(cfg)
    criterion = build_criterion(train_class_counts, cfg, device)

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(cfg, device)
    log_rows: list[dict] = []
    best_val_f1 = 0.0

    # ── Phase 1: Train head only ───────────────────────────────────────────────
    freeze_backbone(model)
    optimizer_p1 = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=cfg.P1_LR,
    )

    best_val_f1 = run_phase(
        phase_name  = "Phase 1 — Frozen backbone (head only)",
        model       = model,
        train_loader= train_loader,
        val_loader  = val_loader,
        optimizer   = optimizer_p1,
        criterion   = criterion,
        scheduler   = None,
        num_epochs  = cfg.P1_EPOCHS,
        device      = device,
        cfg         = cfg,
        best_val_f1 = best_val_f1,
        log_rows    = log_rows,
    )

    # ── Phase 2: Full fine-tune ────────────────────────────────────────────────
    unfreeze_all(model)
    optimizer_p2 = torch.optim.Adam(model.parameters(), lr=cfg.P2_LR)
    scheduler_p2 = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_p2,
        T_max=cfg.P2_EPOCHS,
        eta_min=1e-6,
    )

    best_val_f1 = run_phase(
        phase_name  = "Phase 2 — Full fine-tune",
        model       = model,
        train_loader= train_loader,
        val_loader  = val_loader,
        optimizer   = optimizer_p2,
        criterion   = criterion,
        scheduler   = scheduler_p2,
        num_epochs  = cfg.P2_EPOCHS,
        device      = device,
        cfg         = cfg,
        best_val_f1 = best_val_f1,
        log_rows    = log_rows,
    )

    # ── Test evaluation ────────────────────────────────────────────────────────
    test_and_report(model, test_loader, criterion, cfg, device)

    # ── Save log ───────────────────────────────────────────────────────────────
    save_training_log(log_rows, cfg)

    print("\nDone.")


if __name__ == "__main__":
    main()
