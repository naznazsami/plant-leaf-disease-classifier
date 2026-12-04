"""Baseline: a small CNN trained from scratch (no pretraining) on the same photos.

It answers the question "does fine-tuning a pretrained model actually help?". The baseline uses the same
train/val/test manifests as train.py and is scored on the same test photos, so the numbers are directly
comparable. To keep CPU training short it works on 128x128 images instead of 224x224.

    python baseline_cnn.py                 # ~15 epochs, about 30-40 min on a laptop CPU
    python baseline_cnn.py --resume        # continue after a crash
    python baseline_cnn.py --epochs 1 --limit 300   # quick smoke test

Outputs: models/baseline_cnn.pt, reports/baseline_cnn.json, logs/baseline.log
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import CLASS_NAMES, MEAN, ROOT, STD, ManifestDataset, build_model, read_manifest  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import accuracy_score, f1_score  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from torchvision import transforms as T  # noqa: E402

SIZE = 128
SEED = 0
log = logging.getLogger("baseline")


# ---------------------------------------------------------------- model
def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """4 convolution blocks (32-64-128-256 channels), global average pooling, dropout, linear classifier."""

    def __init__(self, num_classes: int = len(CLASS_NAMES)):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes))

    def forward(self, x):
        return self.head(self.features(x))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------- data
def train_tf() -> T.Compose:
    return T.Compose([
        T.RandomResizedCrop(SIZE, scale=(0.6, 1.0)),
        T.RandomHorizontalFlip(), T.RandomVerticalFlip(), T.RandomRotation(15),
        T.ColorJitter(0.2, 0.2, 0.2, 0.02),
        T.ToTensor(), T.Normalize(MEAN, STD),
    ])


def eval_tf() -> T.Compose:
    return T.Compose([T.Resize(SIZE * 8 // 7), T.CenterCrop(SIZE), T.ToTensor(), T.Normalize(MEAN, STD)])


def rows(split: str, limit: int | None):
    r = read_manifest(split)
    return random.Random(0).sample(r, limit) if limit and limit < len(r) else r


def loader(split, tf, shuffle, args):
    batch_size = args.batch_size
    g = torch.Generator()
    g.manual_seed(SEED)
    return DataLoader(ManifestDataset(rows(split, args.limit), tf), batch_size=batch_size, shuffle=shuffle,
                      num_workers=args.workers, persistent_workers=args.workers > 0, generator=g)


@torch.no_grad()
def predict(model, dl) -> tuple[list[int], list[int]]:
    model.eval()
    preds, labels = [], []
    for x, y in dl:
        preds += model(x).argmax(1).tolist()
        labels += y.tolist()
    return preds, labels


# ---------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch-size", type=int, default=16,
                    help="photos per step; small to fit in little RAM (the first layers store large feature maps)")
    ap.add_argument("--limit", type=int, default=None, help="use at most N images per split (smoke test)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    (ROOT / "logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(ROOT / "logs" / "baseline.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(args.threads)

    smoke = args.limit is not None
    out_model = ROOT / "models" / ("baseline_smoke.pt" if smoke else "baseline_cnn.pt")
    out_last = ROOT / "models" / ("baseline_smoke_last.pt" if smoke else "baseline_last.pt")
    out_model.parent.mkdir(exist_ok=True)

    model = SmallCNN()
    log.info(f"SmallCNN from scratch: {n_params(model):,} parameters, {SIZE}x{SIZE} input, args {vars(args)}")
    train_dl = loader("train", train_tf(), True, args)
    val_dl = loader("val", eval_tf(), False, args)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * len(train_dl),
                                                pct_start=0.15)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    start, best_acc, history, train_minutes = 1, -1.0, [], 0.0

    if args.resume and out_last.exists():
        ck = torch.load(out_last, map_location="cpu", weights_only=False)
        if ck.get("epochs") == args.epochs:
            model.load_state_dict(ck["state_dict"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start, best_acc, history, train_minutes = ck["epoch"] + 1, ck["best_acc"], ck["history"], ck["minutes"]
            log.info(f"resumed after epoch {ck['epoch']} (best val_acc {best_acc:.4f})")
        else:
            log.info("baseline_last.pt was made with a different --epochs value: starting from epoch 1")

    for ep in range(start, args.epochs + 1):
        model.train()
        t0, seen, run_loss, run_ok = time.time(), 0, 0.0, 0
        for i, (x, y) in enumerate(train_dl, 1):
            logits = model(x)
            loss = crit(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            seen += len(y)
            run_loss += loss.item() * len(y)
            run_ok += (logits.argmax(1) == y).sum().item()
            if i % 50 == 0:
                log.info(f"  ep {ep} step {i}/{len(train_dl)}  loss {run_loss / seen:.4f}  acc {run_ok / seen:.4f}  "
                         f"{seen / (time.time() - t0):.0f} img/s")
        p, l = predict(model, val_dl)
        val_acc = accuracy_score(l, p)
        minutes = (time.time() - t0) / 60
        train_minutes += minutes
        history.append({"epoch": ep, "train_loss": run_loss / seen, "train_acc": run_ok / seen, "val_acc": val_acc})
        improved = val_acc > best_acc
        if improved:
            best_acc = val_acc
            torch.save({"state_dict": model.state_dict(), "val_acc": val_acc, "epoch": ep, "size": SIZE}, out_model)
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "epoch": ep, "epochs": args.epochs, "best_acc": best_acc, "history": history,
                    "minutes": train_minutes}, out_last)
        log.info(f"epoch {ep}/{args.epochs} done in {minutes:.1f} min: train_acc {run_ok / seen:.4f}  "
                 f"val_acc {val_acc:.4f}{'  (new best, saved)' if improved else ''}")

    # ---- final test score with the best checkpoint
    model.load_state_dict(torch.load(out_model, map_location="cpu", weights_only=False)["state_dict"])
    p, l = predict(model, loader("test", eval_tf(), False, args))
    acc, f1 = accuracy_score(l, p), f1_score(l, p, average="macro")
    log.info(f"TEST: accuracy {acc:.4f}  macro F1 {f1:.4f}  ({len(l)} images)")
    if smoke:
        log.info("smoke test only: reports/baseline_cnn.json not written")
        return
    result = {
        "model": "SmallCNN (4 conv blocks, trained from scratch)",
        "parameters": n_params(model),
        "pretrained_efficientnet_b0_parameters": n_params(build_model(pretrained=False)),
        "input_size": SIZE, "epochs": args.epochs, "train_minutes": round(train_minutes, 1),
        "best_val_acc": best_acc, "test_accuracy": acc, "test_macro_f1": f1, "num_test_images": len(l),
        "history": history,
    }
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "baseline_cnn.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    log.info("Saved models/baseline_cnn.pt and reports/baseline_cnn.json")


if __name__ == "__main__":
    main()
