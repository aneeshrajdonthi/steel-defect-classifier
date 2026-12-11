"""Export the trained model to ONNX and prove the ONNX model gives the same answers.

    python -m defectcls.export_onnx
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from PIL import Image

from defectcls.data import read_manifest
from defectcls.model import build_model
from defectcls.preprocess import preprocess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--results", default="results")
    ap.add_argument("--manifest", default="artifacts/manifest.csv")
    a = ap.parse_args()
    art, res = Path(a.artifacts), Path(a.results)
    size = json.loads((art / "labels.json").read_text())["img_size"]

    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(art / "model.pt", map_location="cpu"))
    model.eval()

    onnx_path = art / "model.onnx"
    torch.onnx.export(model, torch.zeros(1, 3, size, size), str(onnx_path), input_names=["image"],
                      output_names=["logits"], dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}},
                      opset_version=17, dynamo=False)  # TorchScript exporter: stable for ResNet, no onnxscript needed

    # Parity on every test image: same top-1 class and near-identical logits.
    test = [r for r in read_manifest(a.manifest) if r["split"] == "test"]
    x = np.stack([preprocess(Image.open(r["path"]), size) for r in test]).astype(np.float32)
    with torch.no_grad():
        ref = model(torch.from_numpy(x)).numpy()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": x})[0]
    parity = {
        "images": len(test),
        "top1_agreement": float((ref.argmax(1) == out.argmax(1)).mean()),
        "max_abs_logit_diff": float(np.abs(ref - out).max()),
        "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 1),
    }
    if parity["top1_agreement"] < 1.0:
        raise SystemExit(f"ONNX predictions differ from PyTorch: {parity}")
    m = json.loads((res / "metrics.json").read_text())
    m["onnx_parity"] = parity
    (res / "metrics.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(parity, indent=2))


if __name__ == "__main__":
    main()
