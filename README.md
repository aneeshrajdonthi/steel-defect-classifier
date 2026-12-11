# Steel Surface Defect Classifier

Classifies hot-rolled steel surface images into the six NEU defect types (crazing,
inclusion, patches, pitted surface, rolled-in scale, scratches) with a fine-tuned
**ResNet-18** in **PyTorch**, tracks training in **MLflow**, exports to **ONNX** and serves
it with **FastAPI + ONNX Runtime** in a slim Docker image.

```mermaid
flowchart LR
    D[NEU images<br/>any folder layout] --> S[data.py<br/>label + stratified<br/>70/15/15 split]
    S --> T[train.py<br/>ResNet-18 fine-tune<br/>MLflow tracking]
    T --> E[export_onnx.py<br/>ONNX + parity check]
    E --> A[FastAPI + ONNX Runtime<br/>/predict]
    E --> B[benchmark.py<br/>CPU latency]
```

## Results

<!-- RESULTS:START -->
Measured on the held-out test split (270 images, never used for training or model selection;
train 1260 / val 270). Device: cuda, training time 147.0 s,
best epoch 2 of 6.

| Metric | Value |
|---|---|
| Test accuracy | **99.26%** (2 errors) |
| Test macro F1 | **0.9926** |
| Best validation accuracy | 100.00% |
| ONNX vs PyTorch top-1 agreement | 100% on 270 images (max logit diff 6.26e-06) |
| ONNX model size | 44.7 MB |
| CPU latency, model only (p50 / p95) | 42.09 ms / 51.72 ms |
| CPU latency, API end to end (p50 / p95) | 59.07 ms / 69.67 ms |

![Confusion matrix](results/confusion_matrix.png)

Per-class precision and recall: [`results/classification_report.txt`](results/classification_report.txt).
<!-- RESULTS:END -->

## How it works

- **Data.** NEU has 1,800 grayscale 200×200 images, 300 per class. Copies of the dataset are
  packaged differently, so `defectcls/data.py` labels each image by its folder name or file-name
  prefix (including the original short codes such as `PS_4.bmp`) and makes a fixed, stratified
  70/15/15 train/val/test split (seed 42), saved as `artifacts/manifest.csv`.
- **Training.** ImageNet-pretrained ResNet-18 with a new 6-way head, AdamW + cosine schedule,
  label smoothing 0.05, early stopping on validation accuracy. Augmentations keep the defect
  class: flips, 90° rotations (surface texture has no fixed orientation) and mild
  brightness/contrast changes (lighting varies on the line). Every run is logged to MLflow
  (`mlflow ui` to browse).
- **Evaluation.** The model is chosen on the validation split; the test split is scored once.
  Outputs: accuracy, macro F1, a per-class report and a confusion matrix.
- **Export.** `export_onnx.py` exports with a dynamic batch axis and checks that ONNX Runtime and
  PyTorch agree on the top-1 class for every test image; the export fails otherwise.
- **Serving.** `serve/app.py` runs the ONNX model with ONNX Runtime (no PyTorch in the image),
  uses the same `preprocess()` as evaluation, and rejects non-images (400) and files over 5 MB (413).

## Run it

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or the CUDA build
pip install -r requirements.txt

python scripts/download_neu.py                 # or unzip NEU anywhere and use that folder below
python -m defectcls.data --root data/neu       # label + split -> artifacts/manifest.csv
python -m defectcls.train                      # fine-tune, MLflow, test metrics -> results/
python -m defectcls.export_onnx                # ONNX + parity check
python -m defectcls.benchmark                  # CPU latency, model only and through the API
python -m defectcls.report                     # write the numbers into this README
```

Serve:

```bash
uvicorn serve.app:app --port 8000
curl -F "file=@path/to/image.jpg" localhost:8000/predict
# {"label": "scratches", "confidence": 0.98, "probabilities": {...}, "inference_ms": 6.1}

docker build -t steel-defect-classifier .      # after export, so artifacts/model.onnx exists
docker run -p 8000:8000 steel-defect-classifier
```

`pytest` runs the whole pipeline on a tiny generated dataset (2 epochs, random init), including
ONNX parity and the API, so CI needs no dataset download.

## Layout

```
defectcls/   data.py, model.py, train.py, export_onnx.py, benchmark.py, report.py, preprocess.py
serve/       app.py (FastAPI)
scripts/     download_neu.py
tests/       data and end-to-end pipeline tests
results/     metrics.json, confusion_matrix.png, classification_report.txt (committed)
artifacts/   model.pt, model.onnx, manifest.csv (not committed)
```

## Dataset

K. Song and Y. Yan, *A noise robust method based on completed local binary patterns for hot-rolled
steel strip surface defects*, Applied Surface Science, 2013 (NEU surface defect database).
