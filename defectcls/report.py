"""Write the measured results from results/metrics.json into README.md (between the RESULTS markers)."""
import json
from pathlib import Path

START, END = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"


def main():
    m = json.loads(Path("results/metrics.json").read_text())
    lat, par = m["latency_cpu"], m["onnx_parity"]
    n = m["n_images"]
    body = f"""{START}
Measured on the held-out test split ({n['test']} images, never used for training or model selection;
train {n['train']} / val {n['val']}). Device: {m['device']}, training time {m['train_seconds']} s,
best epoch {m['best_epoch']} of {m['epochs_run']}.

| Metric | Value |
|---|---|
| Test accuracy | **{m['test_accuracy'] * 100:.2f}%** ({m['test_errors']} errors) |
| Test macro F1 | **{m['test_macro_f1']:.4f}** |
| Best validation accuracy | {m['best_val_accuracy'] * 100:.2f}% |
| ONNX vs PyTorch top-1 agreement | {par['top1_agreement'] * 100:.0f}% on {par['images']} images (max logit diff {par['max_abs_logit_diff']:.2e}) |
| ONNX model size | {par['onnx_size_mb']} MB |
| CPU latency, model only (p50 / p95) | {lat['onnx_model_only']['p50_ms']} ms / {lat['onnx_model_only']['p95_ms']} ms |
| CPU latency, API end to end (p50 / p95) | {lat['api_end_to_end']['p50_ms']} ms / {lat['api_end_to_end']['p95_ms']} ms |

![Confusion matrix](results/confusion_matrix.png)

Per-class precision and recall: [`results/classification_report.txt`](results/classification_report.txt).
{END}"""
    readme = Path("README.md")
    text = readme.read_text(encoding="utf-8")
    a, b = text.index(START), text.index(END) + len(END)
    readme.write_text(text[:a] + body + text[b:], encoding="utf-8")
    print("README updated")


if __name__ == "__main__":
    main()
