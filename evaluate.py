"""Evaluate models/best.pt on the held-out PlantVillage test split."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import MODEL_DIR, ROOT, ManifestDataset, eval_transform, load_checkpoint, read_manifest  # noqa: E402

import torch  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=MODEL_DIR / "best.pt")
    ap.add_argument("--split", default="test")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    model, class_names = load_checkpoint(args.checkpoint)
    model = model.to(memory_format=torch.channels_last)
    rows = read_manifest(args.split)
    loader = DataLoader(ManifestDataset(rows, eval_transform()), batch_size=32, num_workers=args.workers)

    preds, labels = [], []
    for i, (x, y) in enumerate(loader, 1):
        preds += model(x.contiguous(memory_format=torch.channels_last)).argmax(1).tolist()
        labels += y.tolist()
        if i % 20 == 0:
            print(f"  {len(labels)}/{len(rows)}", flush=True)

    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")
    idx = list(range(len(class_names)))
    report = classification_report(labels, preds, labels=idx, target_names=class_names, digits=4)
    cm = confusion_matrix(labels, preds, labels=idx)
    confusions = Counter({(class_names[t], class_names[p]): int(cm[t, p])
                          for t in idx for p in idx if t != p and cm[t, p]})

    print(report)
    print(f"{args.split} accuracy: {acc:.4f}   macro F1: {macro_f1:.4f}   ({len(labels)} images)")
    print("Most common confusions (true -> predicted):")
    for (t, p), n in confusions.most_common(10):
        print(f"  {n:3d}  {t}  ->  {p}")

    out = ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "classification_report.txt").write_text(report, encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint), "split": args.split, "num_images": len(labels),
        "accuracy": acc, "macro_f1": macro_f1,
        "top_confusions": [{"true": t, "pred": p, "count": n} for (t, p), n in confusions.most_common(20)],
        "confusion_matrix": cm.tolist(), "class_names": class_names,
    }, indent=2), encoding="utf-8")
    print(f"Saved reports/metrics.json and reports/classification_report.txt")


if __name__ == "__main__":
    main()
