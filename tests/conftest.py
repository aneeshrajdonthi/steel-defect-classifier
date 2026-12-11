import numpy as np
import pytest
from PIL import Image

from defectcls import CLASSES


def make_fake_neu(root, per_class=12, size=64, layout="folders"):
    """Tiny stand-in for NEU: one simple texture per class, so the pipeline has something to learn."""
    rng = np.random.default_rng(0)
    for k, c in enumerate(CLASSES):
        for i in range(per_class):
            base = np.zeros((size, size), np.float32)
            base[:, :: (k + 2)] = 1.0 if k % 2 else 0.0
            base[:: (k + 2), :] += 0.5
            img = (np.clip(base + rng.normal(0, 0.2, base.shape), 0, 1) * 255).astype(np.uint8)
            if layout == "folders":
                d = root / "NEU-DET" / ("train" if i % 4 else "validation") / "images" / c
                d.mkdir(parents=True, exist_ok=True)
                Image.fromarray(img, "L").save(d / f"{c}_{i + 1}.jpg")
            else:
                root.mkdir(parents=True, exist_ok=True)
                code = {"crazing": "Cr", "inclusion": "In", "patches": "Pa", "pitted_surface": "PS",
                        "rolled-in_scale": "RS", "scratches": "Sc"}[c]
                Image.fromarray(img, "L").save(root / f"{code}_{i + 1}.bmp")
    return root


@pytest.fixture
def fake_neu(tmp_path):
    return make_fake_neu(tmp_path / "data")
