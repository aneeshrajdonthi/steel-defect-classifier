"""FastAPI service that classifies a steel-surface image with the exported ONNX model.

    uvicorn serve.app:app --port 8000
    curl -F "file=@sample.jpg" localhost:8000/predict
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError

from defectcls.preprocess import preprocess

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "artifacts/model.onnx"))
LABELS_PATH = Path(os.environ.get("LABELS_PATH", "artifacts/labels.json"))
MAX_BYTES = 5 * 1024 * 1024


class Classifier:
    def __init__(self, model_path: Path, labels_path: Path):
        meta = json.loads(labels_path.read_text())
        self.classes = meta["classes"]
        self.size = meta["img_size"]
        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name
        self.version = hashlib.sha256(model_path.read_bytes()).hexdigest()[:12]

    def predict(self, img: Image.Image) -> dict:
        logits = self.session.run(None, {self.input: preprocess(img, self.size)[None]})[0][0]
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = int(p.argmax())
        return {"label": self.classes[top], "confidence": round(float(p[top]), 4),
                "probabilities": {c: round(float(v), 4) for c, v in zip(self.classes, p)}}


app = FastAPI(title="Steel Defect Classifier", version="1.0.0")
_clf: Classifier | None = None


def classifier() -> Classifier:
    global _clf
    if _clf is None:
        _clf = Classifier(MODEL_PATH, LABELS_PATH)
    return _clf


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL_PATH.exists()}


@app.get("/metadata")
def metadata():
    c = classifier()
    return {"classes": c.classes, "input_size": c.size, "model_sha256": c.version}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "image larger than 5 MB")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(400, "file is not a readable image")
    t0 = time.perf_counter()
    out = classifier().predict(img)
    out["inference_ms"] = round((time.perf_counter() - t0) * 1000, 2)
    return out
