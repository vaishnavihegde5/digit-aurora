from pathlib import Path
import numpy as np
from PIL import Image, ImageOps

MODEL_PATH = Path("artifacts/digit_aurora.keras")


def prepare(image: Image.Image) -> np.ndarray:
    """Convert a canvas image to a centered MNIST-like 28x28 tensor."""
    image = image.convert("L")
    image = ImageOps.invert(image)  # drawable canvas is dark ink on light background
    bbox = image.getbbox()
    if not bbox:
        return np.zeros((1, 28, 28, 1), dtype="float32")
    image = image.crop(bbox)
    image.thumbnail((20, 20))
    canvas = Image.new("L", (28, 28))
    canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
    return np.asarray(canvas, dtype="float32")[None, ..., None] / 255.0


def confidence_compass(probabilities: np.ndarray) -> dict:
    p = probabilities[0]
    ranking = p.argsort()[::-1]
    entropy = float(-(p * np.log(p + 1e-10)).sum() / np.log(10))
    top, runner_up = float(p[ranking[0]]), float(p[ranking[1]])
    return {
        "digit": int(ranking[0]),
        "confidence": top,
        "runner_up": int(ranking[1]),
        "margin": top - runner_up,
        "uncertainty": entropy,
        "needs_review": top < 0.75 or entropy > 0.55,
        "top3": [(int(i), float(p[i])) for i in ranking[:3]],
    }
