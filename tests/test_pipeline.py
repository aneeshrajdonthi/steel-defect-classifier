"""End to end on a tiny fake dataset: split -> train -> ONNX export (with parity check) -> API."""
import io
import json
import subprocess
import sys

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from defectcls import CLASSES


def run(*args, cwd):
    subprocess.run([sys.executable, "-m", *args], cwd=cwd, check=True)


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    from tests.conftest import make_fake_neu

    root = tmp_path_factory.mktemp("e2e")
    make_fake_neu(root / "data")
    art, res = root / "artifacts", root / "results"
    import os
    cwd = os.getcwd()
    run("defectcls.data", "--root", str(root / "data"), "--out", str(art / "manifest.csv"), cwd=cwd)
    run("defectcls.train", "--manifest", str(art / "manifest.csv"), "--epochs", "2", "--img-size", "64",
        "--batch-size", "16", "--no-pretrained", "--artifacts", str(art), "--results", str(res),
        "--experiment", "test", cwd=cwd)
    run("defectcls.export_onnx", "--artifacts", str(art), "--results", str(res),
        "--manifest", str(art / "manifest.csv"), cwd=cwd)
    return art, res


def test_training_writes_metrics_and_onnx_matches_pytorch(trained):
    art, res = trained
    m = json.loads((res / "metrics.json").read_text())
    assert m["n_images"] == {"train": 48, "val": 12, "test": 12}
    assert 0.0 <= m["test_accuracy"] <= 1.0
    assert m["onnx_parity"]["top1_agreement"] == 1.0
    assert (res / "confusion_matrix.png").exists() and (art / "model.onnx").exists()


def test_api_predicts_and_rejects_bad_input(trained, monkeypatch):
    art, _ = trained
    import serve.app as appmod
    monkeypatch.setattr(appmod, "MODEL_PATH", art / "model.onnx")
    monkeypatch.setattr(appmod, "LABELS_PATH", art / "labels.json")
    monkeypatch.setattr(appmod, "_clf", None)
    client = TestClient(appmod.app)

    buf = io.BytesIO()
    Image.fromarray((np.random.rand(200, 200) * 255).astype(np.uint8), "L").save(buf, "JPEG")
    r = client.post("/predict", files={"file": ("s.jpg", buf.getvalue(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in CLASSES
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-3

    assert client.post("/predict", files={"file": ("x.txt", b"not an image")}).status_code == 400
    assert client.get("/metadata").json()["classes"] == CLASSES
    assert client.get("/health").json()["status"] == "ok"
