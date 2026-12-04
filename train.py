"""Fine-tune EfficientNet-B0 on PlantVillage (38 classes) on CPU, in two stages.

Stage 1: frozen ImageNet backbone -> cache pooled features -> train a linear head (fast).
Stage 2: unfreeze the last blocks + head and fine-tune end-to-end with augmentation.

Examples:
    python train.py                     # stage 1 then stage 2
    python train.py --stage 2 --resume  # continue an interrupted stage 2
    python train.py --limit 400 --epochs 1 --out models/smoke   # quick smoke test
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import (  # noqa: E402
    CLASS_NAMES, DATA_DIR, ROOT, ManifestDataset, build_model, eval_transform,
    read_manifest, save_checkpoint, train_transform,
)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

log = logging.getLogger("train")
N_FROZEN_BLOCKS = 5  # EfficientNet-B0 has 7 block stages; stages 5 and 6 are fine-tuned


def setup_logging() -> None:
    (ROOT / "logs").mkdir(exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(ROOT / "logs" / "train.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)


def load_rows(split: str, limit: int | None) -> list[tuple[str, int]]:
    rows = read_manifest(split)
    if limit and limit < len(rows):
        rows = random.Random(0).sample(rows, limit)
    return rows


SEED = 0


def seed_everything(seed: int = SEED) -> None:
    """Fix every random number generator so a retrain gives (nearly) the same result."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _seed_worker(worker_id: int) -> None:
    # Each data-loading worker gets its own, but repeatable, seed for augmentation.
    s = torch.initial_seed() % 2**32
    np.random.seed(s)
    random.seed(s)


def manifest_fingerprint(rows) -> str:
    return hashlib.md5("\n".join(p for p, _ in rows).encode()).hexdigest()[:8]


def make_loader(rows, transform, batch_size, shuffle, workers) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(SEED)
    return DataLoader(ManifestDataset(rows, transform), batch_size=batch_size, shuffle=shuffle,
                      num_workers=workers, persistent_workers=workers > 0, drop_last=False,
                      worker_init_fn=_seed_worker, generator=g)


# ---------------------------------------------------------------- stage 1
@torch.no_grad()
def extract_features(model, loader, desc: str) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    feats, labels, seen, t0 = [], [], 0, time.time()
    for i, (x, y) in enumerate(loader, 1):
        x = x.contiguous(memory_format=torch.channels_last)
        feats.append(model.forward_head(model.forward_features(x), pre_logits=True))
        labels.append(y)
        seen += len(y)
        if i % 50 == 0:
            log.info(f"  {desc}: {seen}/{len(loader.dataset)} ({seen / (time.time() - t0):.0f} img/s)")
    return torch.cat(feats), torch.cat(labels)


def cached_features(model, split, rows, args) -> tuple[torch.Tensor, torch.Tensor]:
    # The cache name includes a fingerprint of the photo list, so a changed manifest never reuses old features.
    cache = DATA_DIR / "features" / f"{split}_{args.limit or 'all'}_{manifest_fingerprint(rows)}.pt"
    if cache.exists():
        return torch.load(cache)
    # Feature extraction runs in the main process (no worker copies) to keep RAM use low.
    loader = make_loader(rows, eval_transform(), 32, False, 0)
    feats = extract_features(model, loader, f"features[{split}]")
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(feats, cache)
    return feats


def stage1(args, out: Path) -> None:
    log.info("=== Stage 1: frozen backbone, linear head on cached features ===")
    model = build_model().to(memory_format=torch.channels_last)
    xtr, ytr = cached_features(model, "train", load_rows("train", args.limit), args)
    xva, yva = cached_features(model, "val", load_rows("val", args.limit), args)
    log.info(f"features: train {tuple(xtr.shape)}, val {tuple(xva.shape)}")

    head = nn.Sequential(nn.Dropout(0.2), nn.Linear(xtr.shape[1], len(CLASS_NAMES)))
    opt = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    epochs = 40
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    best_acc, best_state = -1.0, None
    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(len(xtr))
        for i in range(0, len(perm), 256):
            idx = perm[i:i + 256]
            opt.zero_grad()
            crit(head(xtr[idx]), ytr[idx]).backward()
            opt.step()
        sched.step()
        head.eval()
        with torch.no_grad():
            acc = (head(xva).argmax(1) == yva).float().mean().item()
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.clone() for k, v in head[1].state_dict().items()}
        if ep % 5 == 0:
            log.info(f"  head epoch {ep:2d}/{epochs}  val_acc {acc:.4f}  (best {best_acc:.4f})")

    model.classifier.load_state_dict(best_state)
    save_checkpoint(model, out / "stage1.pt", val_acc=best_acc, stage=1)
    save_checkpoint(model, out / "best.pt", val_acc=best_acc, stage=1)
    log.info(f"Stage 1 done: val_acc {best_acc:.4f} -> {out / 'best.pt'}")


# ---------------------------------------------------------------- stage 2
def forward_partial(model, x):
    """Run the frozen stem/early blocks without autograd, the trainable tail with it."""
    with torch.no_grad():
        x = model.bn1(model.conv_stem(x))
        for blk in model.blocks[:N_FROZEN_BLOCKS]:
            x = blk(x)
    for blk in model.blocks[N_FROZEN_BLOCKS:]:
        x = blk(x)
    x = model.bn2(model.conv_head(x))
    return model.forward_head(x)


def set_trainable(model) -> list[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    tail = [*model.blocks[N_FROZEN_BLOCKS:], model.conv_head, model.bn2, model.classifier]
    params = [p for m in tail for p in m.parameters()]
    for p in params:
        p.requires_grad = True
    return params


def set_train_mode(model) -> None:
    model.train()
    for m in (model.conv_stem, model.bn1, *model.blocks[:N_FROZEN_BLOCKS]):
        m.eval()  # keep frozen BatchNorm statistics fixed


@torch.no_grad()
def evaluate(model, loader) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.contiguous(memory_format=torch.channels_last)).argmax(1)
        correct += (pred == y).sum().item()
        total += len(y)
    return correct / total


def stage2(args, out: Path) -> None:
    log.info(f"=== Stage 2: fine-tune blocks {N_FROZEN_BLOCKS}+ and head, {args.epochs} epochs ===")
    model = build_model(pretrained=False)
    init = torch.load(out / "stage1.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(init["state_dict"])
    best_acc = init["val_acc"]
    model = model.to(memory_format=torch.channels_last)

    train_loader = make_loader(load_rows("train", args.limit), train_transform(), args.batch_size, True, args.workers)
    # Val runs in the main process (no extra worker processes) to keep RAM use low on 8 GB machines.
    val_loader = make_loader(load_rows("val", args.limit), eval_transform(), 32, False, 0)

    params = set_trainable(model)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    total_steps = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    start_epoch = 1

    last = out / "last.pt"
    run_id = manifest_fingerprint(train_loader.dataset.rows)
    if args.resume and last.exists():
        ck = torch.load(last, map_location="cpu", weights_only=False)
        if ck.get("run_id") != run_id:
            # last.pt belongs to an earlier run on a different photo list: resuming it would be wrong.
            log.info("last.pt is from a different training run (other photo list): starting stage 2 from epoch 1")
        else:
            model.load_state_dict(ck["state_dict"])
            opt.load_state_dict(ck["optimizer"])
            sched.load_state_dict(ck["scheduler"])
            start_epoch, best_acc = ck["epoch"] + 1, ck["best_acc"]
            log.info(f"resumed from epoch {ck['epoch']} (best val_acc {best_acc:.4f})")
    log.info(f"start: best val_acc so far {best_acc:.4f}; {len(train_loader.dataset)} train images")

    for ep in range(start_epoch, args.epochs + 1):
        set_train_mode(model)
        t0, seen, run_loss, run_correct = time.time(), 0, 0.0, 0
        for i, (x, y) in enumerate(train_loader, 1):
            x = x.contiguous(memory_format=torch.channels_last)
            logits = forward_partial(model, x)
            loss = crit(logits, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            seen += len(y)
            run_loss += loss.item() * len(y)
            run_correct += (logits.argmax(1) == y).sum().item()
            if i % 50 == 0 or i == len(train_loader):
                rate = seen / (time.time() - t0)
                eta = (len(train_loader.dataset) - seen) / rate / 60
                log.info(f"  ep {ep} step {i}/{len(train_loader)}  loss {run_loss / seen:.4f}  "
                         f"acc {run_correct / seen:.4f}  {rate:.0f} img/s  eta {eta:.1f} min")
        val_acc = evaluate(model, val_loader)
        improved = val_acc > best_acc
        if improved:
            best_acc = val_acc
            save_checkpoint(model, out / "best.pt", val_acc=val_acc, stage=2, epoch=ep)
        torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                    "scheduler": sched.state_dict(), "epoch": ep, "best_acc": best_acc, "run_id": run_id}, last)
        log.info(f"epoch {ep} done in {(time.time() - t0) / 60:.1f} min: val_acc {val_acc:.4f}"
                 f"{'  (new best, saved)' if improved else ''}")
    log.info(f"Stage 2 done: best val_acc {best_acc:.4f} -> {out / 'best.pt'}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["1", "2", "all"], default="all")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--limit", type=int, default=None, help="use at most N images per split (smoke test)")
    ap.add_argument("--workers", type=int, default=1, help="data-loading processes for stage 2 (each uses extra RAM)")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 4) - 4))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "models")
    args = ap.parse_args()

    setup_logging()
    seed_everything()
    torch.set_num_threads(args.threads)
    args.out.mkdir(parents=True, exist_ok=True)
    log.info(f"args: {vars(args)}  torch threads: {torch.get_num_threads()}")
    if args.stage in ("1", "all"):
        stage1(args, args.out)
    if args.stage in ("2", "all"):
        stage2(args, args.out)


if __name__ == "__main__":
    main()
