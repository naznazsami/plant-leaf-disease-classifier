"""Field test: how do the models do on real photos taken outside the lab?

PlantVillage photos are single leaves on plain lab backgrounds. PlantDoc (Singh et al., 2020, CC BY 4.0,
https://github.com/pratikkayal/PlantDoc-Dataset) has leaves cropped from photos taken in fields and gardens.
This script downloads only PlantDoc's TEST folder, maps its 28 classes to our 38, and scores:
  * EfficientNet-B0 fine-tuned (models/best.pt)
  * the small CNN trained from scratch (models/baseline_cnn.pt), if present

    python field_test.py              -> reports/field_test.json  (+ prints a summary)
    python field_test.py --no-download   (use the photos already in data/plantdoc/)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import DATA_DIR, MODEL_DIR, ROOT, CLASS_NAMES, eval_transform  # noqa: E402
from inference import LeafClassifier  # noqa: E402

import torch  # noqa: E402
from PIL import Image  # noqa: E402

REPO = "pratikkayal/PlantDoc-Dataset"
BRANCH = "master"
OUT_DIR = DATA_DIR / "plantdoc" / "test"

# PlantDoc folder name -> our PlantVillage class
PLANTDOC_TO_OURS = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------------------------------------------------------- download
def _get(url: str, tries: int = 5) -> bytes:
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "plant-leaf-classifier-field-test"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001  (slow hotspot: retry anything)
            if i == tries - 1:
                raise
            print(f"  retry {i + 1} after {type(e).__name__}: {url[-60:]}", flush=True)
            time.sleep(2 * (i + 1))
    raise RuntimeError("unreachable")


def test_files() -> list[str]:
    url = f"https://api.github.com/repos/{REPO}/git/trees/{BRANCH}?recursive=1"
    tree = json.loads(_get(url))["tree"]
    return [t["path"] for t in tree if t["type"] == "blob" and t["path"].startswith("test/")
            and Path(t["path"]).suffix.lower() in IMAGE_EXT]


def local_path(p: str) -> Path:
    """Where a PlantDoc file is saved. Some names contain characters Windows forbids (for example '?')."""
    folder, name = p.rsplit("/", 1)
    safe = "".join("_" if ch in '<>:"\\|?*' else ch for ch in name)
    return DATA_DIR / "plantdoc" / folder / safe


def download(workers: int) -> None:
    paths = test_files()
    todo = [p for p in paths if not local_path(p).exists()]
    print(f"PlantDoc test set: {len(paths)} photos, {len(paths) - len(todo)} already here, downloading {len(todo)}")

    def fetch(p: str) -> str | None:
        url = f"https://raw.githubusercontent.com/{REPO}/{BRANCH}/" + urllib.parse.quote(p)
        dest = local_path(p)
        try:
            dest.parent.mkdir(parents=True, exist_ok=True)
            data = _get(url)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
        except Exception as e:  # noqa: BLE001  (one bad file must not stop the rest)
            return f"{p}: {e}"
        return None

    failed = []
    with ThreadPoolExecutor(workers) as pool:
        for i, err in enumerate(pool.map(fetch, todo), 1):
            if err:
                failed.append(err)
            if i % 25 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    if failed:
        print(f"{len(failed)} downloads failed (re-run to retry):", *failed[:5], sep="\n  ")


# ---------------------------------------------------------------- evaluate
def load_rows() -> tuple[list[tuple[Path, int]], list[str]]:
    rows, skipped = [], []
    for folder in sorted(p for p in OUT_DIR.iterdir() if p.is_dir()):
        ours = PLANTDOC_TO_OURS.get(folder.name)
        if ours is None:
            skipped.append(folder.name)
            continue
        label = CLASS_NAMES.index(ours)
        rows += [(f, label) for f in sorted(folder.iterdir()) if f.suffix.lower() in IMAGE_EXT]
    return rows, skipped


def open_rgb(path: Path) -> Image.Image | None:
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except Exception:  # noqa: BLE001  (a few PlantDoc files are broken)
        return None


def summarise(name: str, preds: list[int], probs: list[float], labels: list[int], threshold: float | None) -> dict:
    n = len(labels)
    correct = [p == y for p, y in zip(preds, labels)]
    crop_ok = [CLASS_NAMES[p].split("___")[0] == CLASS_NAMES[y].split("___")[0] for p, y in zip(preds, labels)]
    healthy_ok = [("healthy" in CLASS_NAMES[p]) == ("healthy" in CLASS_NAMES[y]) for p, y in zip(preds, labels)]
    out = {
        "model": name, "num_images": n,
        "accuracy": sum(correct) / n,
        "crop_accuracy": sum(crop_ok) / n,
        "healthy_vs_diseased_accuracy": sum(healthy_ok) / n,
    }
    if threshold is not None:
        keep = [p >= threshold for p in probs]
        kept = sum(keep)
        out.update({
            "threshold": threshold,
            "answered_confidently": kept / n,
            "accuracy_when_confident": (sum(c for c, k in zip(correct, keep) if k) / kept) if kept else 0.0,
            "mistakes_flagged": (sum(1 for c, k in zip(correct, keep) if not c and not k) /
                                 max(1, sum(1 for c in correct if not c))),
        })
    per = defaultdict(lambda: [0, 0])
    for c, y in zip(correct, labels):
        per[CLASS_NAMES[y]][0] += c
        per[CLASS_NAMES[y]][1] += 1
    out["per_class"] = {k: {"correct": v[0], "total": v[1], "accuracy": v[0] / v[1]} for k, v in sorted(per.items())}
    return out


@torch.no_grad()
def run_efficientnet(rows) -> dict:
    clf = LeafClassifier(MODEL_DIR / "best.pt")
    preds, probs, labels = [], [], []
    for i, (path, y) in enumerate(rows, 1):
        img = open_rgb(path)
        if img is None:
            continue
        p = clf.model(clf.transform(img).unsqueeze(0)).softmax(1)[0]
        prob, idx = p.max(0)
        preds.append(int(idx)); probs.append(float(prob)); labels.append(y)
        if i % 50 == 0:
            print(f"  EfficientNet: {i}/{len(rows)}", flush=True)
    return summarise("EfficientNet-B0 fine-tuned (best.pt)", preds, probs, labels, clf.threshold)


@torch.no_grad()
def run_baseline(rows) -> dict | None:
    ck_path = MODEL_DIR / "baseline_cnn.pt"
    if not ck_path.exists():
        return None
    from baseline_cnn import SmallCNN, eval_tf  # noqa: PLC0415
    model = SmallCNN()
    model.load_state_dict(torch.load(ck_path, map_location="cpu", weights_only=False)["state_dict"])
    model.eval()
    tf = eval_tf()
    preds, probs, labels = [], [], []
    for path, y in rows:
        img = open_rgb(path)
        if img is None:
            continue
        p = model(tf(img).unsqueeze(0)).softmax(1)[0]
        prob, idx = p.max(0)
        preds.append(int(idx)); probs.append(float(prob)); labels.append(y)
    return summarise("Small CNN from scratch (baseline_cnn.pt)", preds, probs, labels, None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if not args.no_download:
        download(args.workers)
    rows, skipped = load_rows()
    if skipped:
        print("PlantDoc folders with no matching class (skipped):", ", ".join(skipped))
    print(f"Scoring {len(rows)} field photos from {len({y for _, y in rows})} classes")

    results = {"source": f"https://github.com/{REPO} (test folder), CC BY 4.0", "models": []}
    results["models"].append(run_efficientnet(rows))
    base = run_baseline(rows)
    if base:
        results["models"].append(base)
    out = ROOT / "reports" / "field_test.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print()
    for m in results["models"]:
        line = (f"{m['model']}: {m['accuracy']:.1%} exact class, {m['crop_accuracy']:.1%} right crop, "
                f"{m['healthy_vs_diseased_accuracy']:.1%} healthy-vs-diseased right")
        if "answered_confidently" in m:
            line += (f"\n    confident on {m['answered_confidently']:.0%} of photos, "
                     f"{m['accuracy_when_confident']:.1%} correct when confident, "
                     f"{m['mistakes_flagged']:.0%} of mistakes flagged 'not sure'")
        print(line)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
