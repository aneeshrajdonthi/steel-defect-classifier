"""Find the NEU images, label them, and make a fixed stratified train/val/test split.

Copies of the dataset are laid out differently (Kaggle zips, the original NEU release,
NEU-DET with XML annotations). Rather than depend on one layout, every image under the
root is labelled by its parent folder name or, failing that, by its file-name prefix
(e.g. ``pitted_surface_12.jpg``), and anything that matches no class is skipped.
"""
from __future__ import annotations

import csv
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from defectcls import CLASSES
from defectcls.preprocess import preprocess, to_rgb

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Short codes used by the original release: Cr_1.bmp, In_23.bmp, PS_4.bmp ...
_ALIASES = {"cr": "crazing", "in": "inclusion", "pa": "patches", "ps": "pitted_surface",
            "rs": "rolled-in_scale", "sc": "scratches"}


def _norm(s: str) -> str:
    return re.sub(r"[^a-z]", "", s.lower())


_BY_NORM = {_norm(c): c for c in CLASSES}


def label_for(path: Path) -> str | None:
    folder = _norm(path.parent.name)
    if folder in _BY_NORM:
        return _BY_NORM[folder]
    stem = path.stem.lower()
    for c in sorted(CLASSES, key=len, reverse=True):
        if _norm(stem).startswith(_norm(c)):
            return c
    prefix = re.split(r"[_\-\s]", stem)[0]
    return _ALIASES.get(prefix)


def scan(root: Path) -> list[tuple[Path, str]]:
    items, seen = [], set()
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMAGE_EXT or not p.is_file():
            continue
        label = label_for(p)
        if label is None:
            continue
        # Some archives ship the same image twice (e.g. train/ and a flat copy); keep one per file name+label.
        key = (label, p.name.lower())
        if key in seen:
            continue
        seen.add(key)
        items.append((p, label))
    return items


def stratified_split(items, val=0.15, test=0.15, seed=42):
    by_class = defaultdict(list)
    for path, label in items:
        by_class[label].append(path)
    rng = random.Random(seed)
    rows = []
    for label in sorted(by_class):
        paths = sorted(by_class[label])
        rng.shuffle(paths)
        n = len(paths)
        n_test, n_val = round(n * test), round(n * val)
        for i, p in enumerate(paths):
            split = "test" if i < n_test else "val" if i < n_test + n_val else "train"
            rows.append((p, label, split))
    return rows


def write_manifest(rows, out: Path, root: Path):
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "split"])
        for p, label, split in rows:
            w.writerow([p.resolve().as_posix(), label, split])


def read_manifest(path: Path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def summary(rows) -> dict:
    counts = Counter((r[2], r[1]) if isinstance(r, tuple) else (r["split"], r["label"]) for r in rows)
    out = defaultdict(dict)
    for (split, label), n in sorted(counts.items()):
        out[split][label] = n
    return dict(out)


class DefectDataset(Dataset):
    def __init__(self, rows, size=224, train=False):
        self.rows = rows
        self.size = size
        self.index = {c: i for i, c in enumerate(CLASSES)}
        # Augmentations that keep a defect's class: flips and 90-degree turns (texture has no
        # canonical orientation) and mild brightness/contrast changes (lighting varies on the line).
        self.augment = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomChoice([transforms.RandomRotation((a, a)) for a in (0, 90, 180, 270)]),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
        ]) if train else None

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        img = to_rgb(Image.open(r["path"]))
        if self.augment is not None:
            img = self.augment(img)
        x = torch.from_numpy(preprocess(img, self.size))
        return x, self.index[r["label"]]


def main():
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Label NEU images and write a stratified split manifest")
    ap.add_argument("--root", required=True, help="folder that contains the NEU images (any layout)")
    ap.add_argument("--out", default="artifacts/manifest.csv")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    items = scan(Path(a.root))
    if not items:
        raise SystemExit(f"no NEU images found under {a.root}")
    missing = set(CLASSES) - {l for _, l in items}
    if missing:
        raise SystemExit(f"classes with no images: {sorted(missing)}")
    rows = stratified_split(items, seed=a.seed)
    write_manifest(rows, Path(a.out), Path(a.root))
    print(json.dumps({"images": len(items), "split": summary(rows)}, indent=2))


if __name__ == "__main__":
    main()
