"""Choose the confidence threshold for "not confident" answers.

The threshold is picked on the VALIDATION split only (so the test set stays untouched for scoring):
it is the confidence that 97% of correct validation answers reach. Answers below it are shown as
"not confident". The script then reports how that threshold behaves on the test split.

    python calibrate.py      ->  reports/confidence.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import MODEL_DIR, ROOT, ManifestDataset, eval_transform, load_checkpoint, read_manifest  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

KEEP_CORRECT = 0.97  # share of correct validation answers that must stay "confident"


@torch.no_grad()
def confidences(model, split: str, workers: int) -> tuple[np.ndarray, np.ndarray]:
    rows = read_manifest(split)
    loader = DataLoader(ManifestDataset(rows, eval_transform()), batch_size=32, num_workers=workers)
    conf, correct = [], []
    for i, (x, y) in enumerate(loader, 1):
        p = model(x.contiguous(memory_format=torch.channels_last)).softmax(1)
        top_p, top_i = p.max(1)
        conf += top_p.tolist()
        correct += (top_i == y).tolist()
        if i % 20 == 0:
            print(f"  {split}: {len(conf)}/{len(rows)}", flush=True)
    return np.array(conf), np.array(correct, dtype=bool)


def summary(conf: np.ndarray, correct: np.ndarray, t: float) -> dict:
    keep = conf >= t
    return {
        "threshold": round(float(t), 4),
        "answered_confidently": round(float(keep.mean()), 4),
        "accuracy_when_confident": round(float(correct[keep].mean()) if keep.any() else 0.0, 4),
        "mistakes_flagged": round(float((~keep[~correct]).mean()) if (~correct).any() else 1.0, 4),
        "correct_flagged": round(float((~keep[correct]).mean()), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, default=MODEL_DIR / "best.pt")
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()

    model, _ = load_checkpoint(args.checkpoint)
    model = model.to(memory_format=torch.channels_last)
    vconf, vcorrect = confidences(model, "val", args.workers)
    tconf, tcorrect = confidences(model, "test", args.workers)

    threshold = float(np.quantile(vconf[vcorrect], 1 - KEEP_CORRECT))
    table = [summary(tconf, tcorrect, t) for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)]
    result = {
        "threshold": round(threshold, 4),
        "rule": f"confidence reached by {KEEP_CORRECT:.0%} of correct validation answers",
        "val": summary(vconf, vcorrect, threshold),
        "test": summary(tconf, tcorrect, threshold),
        "test_other_thresholds": table,
        "median_confidence_correct_test": round(float(np.median(tconf[tcorrect])), 4),
        "median_confidence_wrong_test": round(float(np.median(tconf[~tcorrect])), 4) if (~tcorrect).any() else None,
    }
    out = ROOT / "reports" / "confidence.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    t = result["test"]
    print(f"\nThreshold: {threshold:.3f}  ({result['rule']})")
    print(f"Test: {t['answered_confidently']:.1%} answered confidently, "
          f"{t['accuracy_when_confident']:.2%} correct when confident, "
          f"{t['mistakes_flagged']:.0%} of mistakes flagged as not confident")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
