"""Fine-tune ResNet-18 on NEU, track the run in MLflow, and evaluate once on the held-out test split.

    python -m defectcls.train --manifest artifacts/manifest.csv

Writes artifacts/model.pt, artifacts/labels.json and results/{metrics.json, confusion_matrix.png,
classification_report.txt}. The test split is touched exactly once, after model selection on val.
"""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
os.environ.setdefault("MLFLOW_TRACKING_URI", Path("mlruns").resolve().as_uri())
import mlflow
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from defectcls import CLASSES
from defectcls.data import DefectDataset, read_manifest
from defectcls.model import build_model


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(model(x.to(device)).argmax(1).cpu())
        ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def plot_confusion(cm, path: Path):
    fig, ax = plt.subplots(figsize=(6, 5), dpi=130)
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Test-set confusion matrix")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="artifacts/manifest.csv")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--patience", type=int, default=4, help="stop after this many epochs without val improvement")
    ap.add_argument("--no-pretrained", action="store_true", help="random init (used by tests; real runs use ImageNet weights)")
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 is safest on Windows)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--results", default="results")
    ap.add_argument("--experiment", default="neu-defect-classifier")
    a = ap.parse_args()

    set_seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    art, res = Path(a.artifacts), Path(a.results)
    art.mkdir(parents=True, exist_ok=True)
    res.mkdir(parents=True, exist_ok=True)

    rows = read_manifest(a.manifest)
    split = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    loaders = {
        s: DataLoader(DefectDataset(split[s], a.img_size, train=(s == "train")), batch_size=a.batch_size,
                      shuffle=(s == "train"), num_workers=a.workers)
        for s in split
    }

    model = build_model(pretrained=not a.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.05)

    mlflow.set_experiment(a.experiment)
    with mlflow.start_run() as run:
        mlflow.log_params({k: v for k, v in vars(a).items() if k not in ("artifacts", "results")} |
                          {"model": "resnet18", "device": device.type,
                           **{f"n_{s}": len(v) for s, v in split.items()}})
        best_acc, best_state, best_epoch, stale = -1.0, None, 0, 0
        t0 = time.perf_counter()
        for epoch in range(1, a.epochs + 1):
            model.train()
            total, n = 0.0, 0
            for x, y in loaders["train"]:
                x, y = x.to(device), y.to(device)
                opt.zero_grad()
                loss = loss_fn(model(x), y)
                loss.backward()
                opt.step()
                total += loss.item() * len(y)
                n += len(y)
            sched.step()
            yv, pv = predict(model, loaders["val"], device)
            val_acc = accuracy_score(yv, pv)
            mlflow.log_metrics({"train_loss": total / n, "val_accuracy": val_acc}, step=epoch)
            print(f"epoch {epoch:2d}  train_loss {total / n:.4f}  val_acc {val_acc:.4f}", flush=True)
            if val_acc > best_acc:
                best_acc, best_state, best_epoch, stale = val_acc, copy.deepcopy(model.state_dict()), epoch, 0
            else:
                stale += 1
                if stale >= a.patience:
                    print(f"early stop: no val improvement for {a.patience} epochs")
                    break
        train_seconds = time.perf_counter() - t0

        model.load_state_dict(best_state)
        yt, pt = predict(model, loaders["test"], device)
        cm = confusion_matrix(yt, pt, labels=list(range(len(CLASSES))))
        report = classification_report(yt, pt, labels=list(range(len(CLASSES))), target_names=CLASSES, digits=4,
                                       zero_division=0)
        metrics = {
            "test_accuracy": round(float(accuracy_score(yt, pt)), 4),
            "test_macro_f1": round(float(f1_score(yt, pt, average="macro")), 4),
            "best_val_accuracy": round(float(best_acc), 4),
            "best_epoch": best_epoch,
            "epochs_run": epoch,
            "train_seconds": round(train_seconds, 1),
            "device": device.type,
            "pretrained": not a.no_pretrained,
            "n_images": {s: len(v) for s, v in split.items()},
            "test_errors": int((yt != pt).sum()),
            "mlflow_run_id": run.info.run_id,
        }
        mlflow.log_metrics({k: metrics[k] for k in ("test_accuracy", "test_macro_f1")})

        torch.save(best_state, art / "model.pt")
        (art / "labels.json").write_text(json.dumps({"classes": CLASSES, "img_size": a.img_size}, indent=2))
        (res / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (res / "classification_report.txt").write_text(report)
        plot_confusion(cm, res / "confusion_matrix.png")
        for f in ("metrics.json", "classification_report.txt", "confusion_matrix.png"):
            mlflow.log_artifact(str(res / f))
        print(report)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
