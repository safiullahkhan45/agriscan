import os
import shutil
from pathlib import Path
import random

raw_dir = Path("data/raw/mendeley_cotton")
processed_dir = Path("data/processed")

# Only these 5 classes for MVP
KEEP_CLASSES = [
    "Cotton_Curl_Virus",
    "Leaf_Reddening", 
    "Herbicide_Growth_Damage",
    "Bacterial_Blight",
    "Healthy"
]

TRAIN, VAL, TEST = 0.70, 0.15, 0.15
random.seed(42)

for cls in KEEP_CLASSES:
    images = list((raw_dir / cls).glob("*.jpg")) + \
             list((raw_dir / cls).glob("*.png"))
    random.shuffle(images)
    
    n = len(images)
    train_end = int(n * TRAIN)
    val_end = train_end + int(n * VAL)
    
    splits = {
        "train": images[:train_end],
        "val":   images[train_end:val_end],
        "test":  images[val_end:]
    }
    
    for split, files in splits.items():
        dest = processed_dir / split / cls
        dest.mkdir(parents=True, exist_ok=True)
        for f in files:
            shutil.copy(f, dest / f.name)
    
    print(f"{cls}: {int(n*TRAIN)} train / {int(n*VAL)} val / {n - int(n*TRAIN) - int(n*VAL)} test")

print("\nSplit complete. Ready for training.")
