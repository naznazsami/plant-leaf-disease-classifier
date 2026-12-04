"""Fetch PlantVillage color images and build leaf-grouped train/val/test manifests.

Source: https://huggingface.co/datasets/mohanty/PlantVillage (CC BY-SA 3.0).

The 2 GB data.zip on Hugging Face also holds grayscale and segmented copies. Instead of downloading
all of it, this script reads the zip's central directory with HTTP range requests and fetches only the
color images it needs, one member at a time. That keeps the download small on slow or metered links.

    python prepare_data.py                         # subset: 300 train + 60 test images per class
    python prepare_data.py --train-per-class 0 --test-per-class 0   # all ~54k color images
    python prepare_data.py --boost-per-class 800   # subset + up to 800 photos for the 4 hardest classes

Re-running is safe: images already on disk are skipped, so you can top up a subset later.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import (  # noqa: E402
    CLASS_NAMES, DATA_DIR, IMAGE_ROOT, MANIFEST_DIR, ROOT, pretty_name, write_labels,
)
from remote_zip import RemoteZip, build_index, fetch_member, load_index  # noqa: E402

from huggingface_hub import hf_hub_download  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

REPO_ID = "mohanty/PlantVillage"
ZIP_URL = f"https://huggingface.co/datasets/{REPO_ID}/resolve/main/data.zip"
DOWNLOAD_DIR = DATA_DIR / "download"
INDEX_PATH = DOWNLOAD_DIR / "zip_index.json"
SMALL_FILES = ["splits/color_train.txt", "splits/color_test.txt", "leaf_grouping/leaf-map.json"]
COLOR_PREFIX = "raw/color/"
VAL_FOLDS = 10  # 1 of 10 folds of the (sampled) train list -> validation (~10%)
SEED = 42


# ------------------------------------------------------------------ image download
def fetch_images(paths: list[str], workers: int) -> None:
    todo = [p for p in paths if not (IMAGE_ROOT / p).exists()]
    print(f"{len(paths) - len(todo)} images already on disk, {len(todo)} to fetch")
    if not todo:
        return
    rz = RemoteZip(ZIP_URL)
    if not INDEX_PATH.exists():
        print("Reading the data.zip central directory (one-time) ...")
        build_index(rz, INDEX_PATH, COLOR_PREFIX)
    index = {name[name.index(COLOR_PREFIX):]: (off, csize, method)
             for name, off, csize, method, _ in load_index(INDEX_PATH)}
    missing = [p for p in todo if p not in index]
    if missing:
        print(f"  warning: {len(missing)} listed images are not in data.zip, skipping")
    todo = [p for p in todo if p in index]
    t0, done, nbytes, failed = time.time(), 0, 0, []
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fetch_member, rz, *index[p], IMAGE_ROOT / p): p for p in todo}
        for fut in as_completed(futures):
            try:
                nbytes += fut.result()
            except Exception as e:  # keep going; a re-run picks up anything that failed
                failed.append(futures[fut])
                print(f"  failed {futures[fut]}: {e}")
            done += 1
            if done % 250 == 0 or done == len(todo):
                rate = nbytes / (time.time() - t0)
                eta = (len(todo) - done) * (nbytes / max(1, done - len(failed))) / max(rate, 1) / 60
                print(f"  {done}/{len(todo)}  {nbytes / 1e6:.0f} MB  {rate / 1e3:.0f} KB/s  eta {eta:.1f} min",
                      flush=True)
    if failed:
        print(f"{len(failed)} images failed to download; re-run prepare_data.py to retry them.")


# ------------------------------------------------------------------ splits & manifests
def download_small_files() -> None:
    for name in SMALL_FILES:
        if not (DOWNLOAD_DIR / name).exists():
            print(f"Downloading {name} ...")
            hf_hub_download(REPO_ID, name, repo_type="dataset", local_dir=DOWNLOAD_DIR)


def read_split(name: str) -> list[str]:
    lines = (DOWNLOAD_DIR / "splits" / f"color_{name}.txt").read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip()]


def class_of(rel: str) -> str:
    return rel.split("/")[2]


# Classes the first model found hardest (lowest test F1). They get more training photos.
BOOST_CLASSES = [
    "Tomato___Late_blight",
    "Tomato___Early_blight",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
]


def sample_per_class(paths: list[str], per_class: int, boost: dict[str, int] | None = None) -> list[str]:
    """Pick up to `per_class` photos per class (seeded), or `boost[class]` photos for boosted classes.

    The random draws are made in exactly the same order whether or not a class is boosted, so
    boosting some classes never changes which photos the other classes get.
    """
    if per_class <= 0:
        return paths
    boost = boost or {}
    by_class = defaultdict(list)
    for p in paths:
        by_class[class_of(p)].append(p)
    rng = random.Random(SEED)
    out = []
    for c in sorted(by_class):
        ps = sorted(by_class[c])
        chosen = ps if len(ps) <= per_class else rng.sample(ps, per_class)
        if boost.get(c, 0) > len(chosen):
            # keep the normal picks and add extra ones with a separate, class-specific generator
            rest = [p for p in ps if p not in set(chosen)]
            extra_rng = random.Random(f"{SEED}-{c}")
            chosen = chosen + extra_rng.sample(rest, min(len(rest), boost[c] - len(chosen)))
        out += chosen
    return out


def leaf_id(rel_path: str, class_name: str, leaf_map: dict) -> str:
    """Same grouping logic as the dataset's plant_village.py loader."""
    ident = rel_path.split("/")[-1].replace("_final_masked", "")
    if "___" in ident:
        ident = ident.split("___")[-1]
    ident = ident.split("copy")[0]
    for ext in (".jpg", ".JPG", ".png", ".PNG"):
        ident = ident.replace(ext, "")
    ident = ident.strip()
    suggestions = leaf_map.get(ident.lower().strip())
    if suggestions:
        if len(suggestions) == 1:
            return suggestions[0]
        for s in suggestions:
            if class_name in s:
                return s
    return f"fallback_{class_name}_{ident}"


def write_manifest(split: str, rows: list[tuple[str, int]]) -> None:
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    with open(MANIFEST_DIR / f"{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "label", "class_name"])
        for path, label in rows:
            w.writerow([path, label, CLASS_NAMES[label]])


def build_manifests(train_paths: list[str], test_paths: list[str]) -> None:
    class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
    leaf_map = json.loads((DOWNLOAD_DIR / "leaf_grouping" / "leaf-map.json").read_text(encoding="utf-8"))

    def to_rows(paths):
        return [(p, class_to_idx[class_of(p)]) for p in paths if (IMAGE_ROOT / p).exists()]

    train_all, test = to_rows(train_paths), to_rows(test_paths)
    labels = [lbl for _, lbl in train_all]
    groups = [leaf_id(p, CLASS_NAMES[lbl], leaf_map) for p, lbl in train_all]
    sgkf = StratifiedGroupKFold(n_splits=VAL_FOLDS, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(train_all, labels, groups))
    train = [train_all[i] for i in train_idx]
    val = [train_all[i] for i in val_idx]
    assert not {groups[i] for i in train_idx} & {groups[i] for i in val_idx}, "leaf leakage train/val"

    for split, rows in (("train", train), ("val", val), ("test", test)):
        write_manifest(split, rows)
    write_labels()

    counts = {s: Counter(lbl for _, lbl in r) for s, r in (("train", train), ("val", val), ("test", test))}
    print(f"\n{'class':55s} {'train':>6s} {'val':>5s} {'test':>5s}")
    for i, c in enumerate(CLASS_NAMES):
        print(f"{c:55s} {counts['train'][i]:6d} {counts['val'][i]:5d} {counts['test'][i]:5d}")
    print(f"{'TOTAL':55s} {len(train):6d} {len(val):5d} {len(test):5d}")
    copy_examples(test)


def copy_examples(test: list[tuple[str, int]], n: int = 8) -> None:
    ex_dir = ROOT / "examples"
    ex_dir.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    for lbl in rng.sample(sorted({l for _, l in test}), n):
        path = rng.choice([p for p, l in test if l == lbl])
        safe = pretty_name(CLASS_NAMES[lbl]).replace(" — ", "__").replace(" ", "_")
        safe = "".join(ch for ch in safe if ch.isalnum() or ch in "_-,()")
        shutil.copy(IMAGE_ROOT / path, ex_dir / f"{safe}.jpg")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-per-class", type=int, default=300, help="0 = all images of the official train split")
    ap.add_argument("--test-per-class", type=int, default=60, help="0 = all images of the official test split")
    ap.add_argument("--workers", type=int, default=8, help="parallel download connections")
    ap.add_argument("--boost-per-class", type=int, default=0,
                    help="train+val photos for the hardest classes (BOOST_CLASSES); 0 = no boost")
    args = ap.parse_args()

    download_small_files()
    boost = {c: args.boost_per_class for c in BOOST_CLASSES} if args.boost_per_class else None
    train_paths = sample_per_class(read_split("train"), args.train_per_class, boost)
    test_paths = sample_per_class(read_split("test"), args.test_per_class)
    print(f"Selected {len(train_paths)} train+val and {len(test_paths)} test images")
    fetch_images(train_paths + test_paths, args.workers)
    build_manifests(train_paths, test_paths)


if __name__ == "__main__":
    main()
