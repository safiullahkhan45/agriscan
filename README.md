# AgriScan — Cotton Leaf Disease Detection

AgriScan classifies cotton leaf photos into one of five conditions and returns
a recommended action, via a FastAPI inference endpoint backed by a
fine-tuned EfficientNet-B0 model.

## Features

- **5-class cotton leaf classifier**: Bacterial Blight, Curl Virus, Healthy,
  Herbicide Growth Damage, Leaf Reddening.
- **REST API** (`/predict`) — upload an image, get back the predicted class,
  a confidence score, per-class probabilities, and a recommended treatment
  action.
- **Two-phase transfer learning** — EfficientNet-B0 (ImageNet-pretrained),
  first trained head-only then fully fine-tuned, with class-weighted loss
  and a weighted sampler to handle class imbalance.
- **Dataset tooling** — scripts to merge raw sources, audit image quality
  (corruption, resolution, near-duplicates via perceptual hashing), remove
  bad/duplicate images, and produce a stratified train/val/test split.

## Architecture

```mermaid
flowchart LR
    subgraph Data Pipeline
        A[Raw datasets\nAgriScanData + Mendeley] --> B[merge_datasets.py\nmerge + dedupe]
        B --> C[audit.py\nquality report]
        C --> D[remove_garbage.py\ndrop flagged/dupe images]
        D --> E[split.py\nstratified 70/15/15 split]
    end

    subgraph Training - Google Colab
        E --> F[train.py\nEfficientNet-B0, timm\nPhase 1: frozen backbone\nPhase 2: full fine-tune]
        F --> G[(best_model.pth)]
    end

    subgraph Serving
        G --> H[api/main.py\nFastAPI app]
        I[Client image upload] -->|POST /predict| H
        H --> J[disease + confidence\n+ recommended action]
    end
```

**Data flow**: raw images are merged and deduplicated, audited for quality
issues, cleaned, then split into train/val/test sets. Training happens in
two phases on the `EfficientNet-B0` backbone (via `timm`); the checkpoint
with the best validation macro-F1 is saved to `models/best_model.pth`. The
FastAPI service loads that checkpoint at startup and serves predictions
over HTTP.

## Project structure

```
agriscan/
├── api/
│   └── main.py          # FastAPI app: /predict endpoint, model loading, class actions
├── data/
│   ├── raw/              # per-class source images (bacterial_blight/, healthy/, ...)
│   ├── merge_datasets.py # merges raw sources into data/raw/merged/
│   └── extras/           # candidate classes not yet in the MVP label set
├── models/
│   └── best_model.pth    # checkpoint served by the API (gitignored)
├── notebooks/
│   └── data_audit.ipynb  # exploratory version of the audit checks
├── audit.py               # dataset quality audit -> data/audit_report_v3.txt
├── remove_garbage.py       # exact-duplicate finder (hash-based, per class folder)
├── split.py                # stratified train/val/test split -> data/processed/
├── train.py                # two-phase training script (run on Colab/GPU)
└── run.py                  # local dev server entrypoint (uvicorn)
```

## Setup

Requires Python 3.11+.

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

`requirements.txt` is grouped into API/serving, dataset-tooling, and
training-only sections — `timm`/`scikit-learn`/`tqdm` are only needed if
you're running `train.py`.

## How to run

### 1. Serve the API

The API expects a trained checkpoint at `models/best_model.pth`.

```bash
python run.py
```

Env vars: `HOST` (default `127.0.0.1`), `PORT` (default `8000`), `RELOAD`
(default `true`).

Test it:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "file=@/path/to/leaf.jpg"
```

Response:

```json
{
  "disease": "Bacterial_Blight",
  "confidence": 92.4,
  "action": "Apply copper-based bactericide. Remove and destroy infected leaves. Avoid overhead irrigation.",
  "all_scores": {
    "Bacterial_Blight": 92.4,
    "Cotton_Curl_Virus": 3.1,
    "Healthy": 2.0,
    "Herbicide_Growth_Damage": 1.5,
    "Leaf_Reddening": 1.0
  }
}
```

### 2. Rebuild the dataset (optional)

```bash
python data/merge_datasets.py   # merge raw sources into data/raw/merged/
python audit.py                 # write data/audit_report_v3.txt
python remove_garbage.py        # report exact-duplicate files
python split.py                 # produce data/processed/{train,val,test}/<class>/
```

### 3. Train a new model (Google Colab)

`train.py` is written to run on Colab with a GPU; see the header comment
in the file for the full step-by-step (mount Drive, upload/extract
`cotton_dataset.zip`, `pip install timm scikit-learn tqdm`, then
`python train.py`). It writes `best_model.pth` (best checkpoint by
validation macro-F1) and `training_log.csv` (per-epoch metrics) to the
working directory — copy `best_model.pth` into `models/` to serve it.

## Model details

- **Backbone**: `efficientnet_b0` (ImageNet-pretrained, via `timm`),
  classifier head replaced for 5 classes.
- **Training**: Phase 1 trains only the classifier head (10 epochs, Adam,
  lr=1e-3); Phase 2 unfreezes the full network for fine-tuning (20 epochs,
  Adam, lr=1e-4, cosine annealing).
- **Class imbalance handling**: `WeightedRandomSampler` on the training
  set plus inverse-frequency class weights in the loss.
- **Input**: 224×224 RGB, ImageNet mean/std normalization.
- **Selection metric**: macro-F1 on the validation set.
