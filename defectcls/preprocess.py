"""One preprocessing function shared by evaluation, ONNX parity checks and the API,
so the served model sees exactly what it was evaluated on."""
import numpy as np
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def to_rgb(img: Image.Image) -> Image.Image:
    # NEU images are 8-bit grayscale; ImageNet backbones expect 3 channels.
    return img.convert("RGB")


def preprocess(img: Image.Image, size: int = 224) -> np.ndarray:
    """PIL image -> float32 array of shape (3, size, size), ImageNet-normalised."""
    img = to_rgb(img).resize((size, size), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1).copy()
