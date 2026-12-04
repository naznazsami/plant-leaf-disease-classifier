"""Prediction helpers shared by the web app and the scripts.

LeafClassifier wraps the trained model and adds:
  * a confidence threshold: below it the answer is reported as "not confident"
  * Grad-CAM: a heatmap showing which parts of the photo the model used for its answer
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from common import IMAGE_SIZE, MODEL_DIR, RESIZE_SIZE, ROOT, eval_transform, load_checkpoint, pretty_name

CONFIDENCE_PATH = ROOT / "reports" / "confidence.json"
DEFAULT_THRESHOLD = 0.5  # used only until calibrate.py has been run


@dataclass
class Prediction:
    top: list[tuple[str, str, float]]  # (class_name, readable label, probability), best first
    confident: bool
    threshold: float

    @property
    def class_name(self) -> str:
        return self.top[0][0]

    @property
    def label(self) -> str:
        return self.top[0][1]

    @property
    def probability(self) -> float:
        return self.top[0][2]


def load_threshold(path: Path = CONFIDENCE_PATH) -> float:
    if path.exists():
        return float(json.loads(path.read_text(encoding="utf-8"))["threshold"])
    return DEFAULT_THRESHOLD


class LeafClassifier:
    def __init__(self, checkpoint: Path = MODEL_DIR / "best.pt", threshold: float | None = None):
        self.model, self.class_names = load_checkpoint(checkpoint)
        self.labels = [pretty_name(c) for c in self.class_names]
        self.transform = eval_transform()
        self.threshold = load_threshold() if threshold is None else threshold

    def _tensor(self, image: Image.Image) -> torch.Tensor:
        return self.transform(image.convert("RGB")).unsqueeze(0)

    @torch.no_grad()
    def predict(self, image: Image.Image, k: int = 5) -> Prediction:
        probs = self.model(self._tensor(image)).softmax(1)[0]
        top = probs.topk(k)
        rows = [(self.class_names[i], self.labels[i], float(p)) for p, i in zip(top.values, top.indices)]
        return Prediction(rows, confident=rows[0][2] >= self.threshold, threshold=self.threshold)

    def gradcam(self, image: Image.Image, class_index: int | None = None, size: int = 448) -> Image.Image:
        """Return the photo (cropped the same way the model sees it) with a Grad-CAM heatmap on top.

        Grad-CAM weights the last convolutional feature map (7x7x1280) by how much each channel
        raises the score of the predicted class, giving a coarse map of the regions that mattered.
        """
        x = self._tensor(image)
        with torch.enable_grad():
            feats = self.model.forward_features(x)          # (1, 1280, 7, 7)
            feats.retain_grad()
            logits = self.model.forward_head(feats)
            if class_index is None:
                class_index = int(logits.argmax(1))
            logits[0, class_index].backward()
        weights = feats.grad.mean(dim=(2, 3), keepdim=True)  # importance of each channel
        cam = F.relu((weights * feats).sum(1, keepdim=True)).detach()
        cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        self.model.zero_grad(set_to_none=True)

        base = np.asarray(_model_view(image.convert("RGB"), size), dtype=np.float32) / 255.0
        color = _colormap(cam)
        alpha = (0.6 * cam ** 1.5)[..., None]  # weak regions stay almost clear
        out = base * (1 - alpha) + color * alpha
        return Image.fromarray((out * 255).clip(0, 255).astype(np.uint8))


def _model_view(image: Image.Image, size: int) -> Image.Image:
    """Crop the original photo exactly like eval_transform (resize short side, centre crop), at `size` pixels."""
    w, h = image.size
    side = round(min(w, h) * IMAGE_SIZE / RESIZE_SIZE)
    left, top = (w - side) // 2, (h - side) // 2
    return image.crop((left, top, left + side, top + side)).resize((size, size), Image.BICUBIC)


# Dark purple -> red -> orange -> yellow ("inferno"-like), no matplotlib needed.
_ANCHORS = np.array([
    [0.00, 0.00, 0.00, 0.02],
    [0.25, 0.34, 0.06, 0.43],
    [0.50, 0.73, 0.21, 0.33],
    [0.75, 0.98, 0.55, 0.04],
    [1.00, 0.99, 0.99, 0.64],
])


def _colormap(v: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(v, _ANCHORS[:, 0], _ANCHORS[:, c]) for c in (1, 2, 3)], axis=-1)
