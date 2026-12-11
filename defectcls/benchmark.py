"""Measure CPU latency of the ONNX model, raw and through the HTTP API.

    python -m defectcls.benchmark
"""
import argparse
import io
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from defectcls.data import read_manifest
from defectcls.preprocess import preprocess


def pct(xs):
    xs = np.array(xs)
    return {"p50_ms": round(float(np.percentile(xs, 50)), 2), "p95_ms": round(float(np.percentile(xs, 95)), 2),
            "p99_ms": round(float(np.percentile(xs, 99)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--results", default="results")
    ap.add_argument("--manifest", default="artifacts/manifest.csv")
    ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    art, res = Path(a.artifacts), Path(a.results)
    size = json.loads((art / "labels.json").read_text())["img_size"]
    test = [r for r in read_manifest(a.manifest) if r["split"] == "test"]
    paths = [test[i % len(test)]["path"] for i in range(a.n)]

    sess = ort.InferenceSession(str(art / "model.onnx"), providers=["CPUExecutionProvider"])
    batch = [preprocess(Image.open(p), size)[None] for p in paths]
    for x in batch[:20]:
        sess.run(None, {"image": x})
    model_ms = []
    for x in batch:
        t0 = time.perf_counter()
        sess.run(None, {"image": x})
        model_ms.append((time.perf_counter() - t0) * 1000)

    # End to end through the API: upload, decode, preprocess, infer, JSON response.
    from fastapi.testclient import TestClient
    from serve.app import app
    client = TestClient(app)
    files = [Path(p).read_bytes() for p in paths]
    for b in files[:10]:
        client.post("/predict", files={"file": ("x.jpg", io.BytesIO(b))})
    api_ms = []
    for b in files:
        t0 = time.perf_counter()
        r = client.post("/predict", files={"file": ("x.jpg", io.BytesIO(b))})
        api_ms.append((time.perf_counter() - t0) * 1000)
        r.raise_for_status()

    import platform
    latency = {"onnx_model_only": pct(model_ms), "api_end_to_end": pct(api_ms), "requests": a.n,
               "cpu": platform.processor() or platform.machine(), "threads": "onnxruntime default"}
    m = json.loads((res / "metrics.json").read_text())
    m["latency_cpu"] = latency
    (res / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(latency, indent=2))


if __name__ == "__main__":
    main()
