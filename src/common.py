"""Shared paths, model factory, transforms and dataset used by training, evaluation and the app."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Keep the Hugging Face / torch caches on this drive (C: is nearly full).
os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "hf"))
os.environ.setdefault("TORCH_HOME", str(ROOT / ".cache" / "torch"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
# NumPy's OpenBLAS reserves a memory buffer per thread at start-up; on a laptop with little free RAM that
# alone can fail ("Memory allocation still failed"). PyTorch does the heavy maths, so 1 thread is enough here.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch  # noqa: E402
import timm  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import Dataset  # noqa: E402
from torchvision import transforms as T  # noqa: E402

DATA_DIR = ROOT / "data"
IMAGE_ROOT = DATA_DIR / "plantvillage"
MANIFEST_DIR = DATA_DIR / "manifests"
MODEL_DIR = ROOT / "models"
LABELS_PATH = MODEL_DIR / "labels.json"

MODEL_NAME = "efficientnet_b0.ra_in1k"
IMAGE_SIZE = 224
RESIZE_SIZE = 256
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]


def pretty_name(class_name: str) -> str:
    """'Tomato___Late_blight' -> 'Tomato — Late blight'."""
    crop, _, condition = class_name.partition("___")
    crop = crop.replace("_", " ").replace(" ,", ",").strip()
    condition = condition.replace("_", " ").strip()
    condition = condition[:1].upper() + condition[1:]
    return f"{crop} — {condition}"


def build_model(num_classes: int = len(CLASS_NAMES), pretrained: bool = True) -> torch.nn.Module:
    return timm.create_model(MODEL_NAME, pretrained=pretrained, num_classes=num_classes)


def eval_transform() -> T.Compose:
    return T.Compose([
        T.Resize(RESIZE_SIZE),
        T.CenterCrop(IMAGE_SIZE),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
    ])


def train_transform() -> T.Compose:
    return T.Compose([
        T.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(15),
        T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02),
        T.ToTensor(),
        T.Normalize(MEAN, STD),
        # Randomly blank out a patch so the model can't depend on any single region
        # (for example the black background many corn photos have).
        T.RandomErasing(p=0.3, scale=(0.02, 0.15), value=0),
    ])


def read_manifest(split: str) -> list[tuple[str, int]]:
    with open(MANIFEST_DIR / f"{split}.csv", newline="", encoding="utf-8") as f:
        return [(row["path"], int(row["label"])) for row in csv.DictReader(f)]


class ManifestDataset(Dataset):
    def __init__(self, rows: list[tuple[str, int]], transform):
        self.rows = rows
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        path, label = self.rows[idx]
        with Image.open(IMAGE_ROOT / path) as img:
            img = img.convert("RGB")
        return self.transform(img), label


def save_checkpoint(model: torch.nn.Module, path: Path, **extra) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": MODEL_NAME,
        "class_names": CLASS_NAMES,
        "image_size": IMAGE_SIZE,
        "state_dict": model.state_dict(),
        **extra,
    }, path)


def load_checkpoint(path: Path = MODEL_DIR / "best.pt") -> tuple[torch.nn.Module, list[str]]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    class_names = ckpt["class_names"]
    model = build_model(len(class_names), pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, class_names


def write_labels() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LABELS_PATH.write_text(json.dumps(CLASS_NAMES, indent=2), encoding="utf-8")
