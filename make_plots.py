"""Draw the result figures into reports/figures/ (PNG, for the README and the presentation).

Reads only files the other scripts already wrote:
  logs/train.log, reports/v1/train_v1.log      -> training curves
  reports/metrics.json, reports/v1/metrics.json -> per-class F1, confusion matrix
  reports/confidence.json                      -> confidence threshold trade-off
  reports/baseline_cnn.json (optional)         -> baseline curves and model comparison
  reports/field_test.json (optional)           -> lab vs field photos

    pip install matplotlib        (once; it is not needed by the app)
    python make_plots.py
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, PowerNorm  # noqa: E402

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
FIG = REPORTS / "figures"

# Palette (validated categorical order: blue, orange, aqua) + text and grid inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY = "#9c9c9c"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_BLUES = ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "text.color": TEXT, "axes.labelcolor": TEXT2, "axes.edgecolor": GRID, "axes.titlecolor": TEXT,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "lines.linewidth": 2,
})


def short(name: str) -> str:
    crop, _, cond = name.partition("___")
    crop = crop.replace("_(maize)", "").replace("_(including_sour)", "").replace(",_bell", "").replace("_", " ")
    cond = (cond.replace("Cercospora_leaf_spot Gray_leaf_spot", "Gray leaf spot")
            .replace("Spider_mites Two-spotted_spider_mite", "Spider mites")
            .replace("Haunglongbing_(Citrus_greening)", "Citrus greening")
            .replace("Leaf_blight_(Isariopsis_Leaf_Spot)", "Leaf blight")
            .replace("Esca_(Black_Measles)", "Esca").replace("Tomato_Yellow_Leaf_Curl_Virus", "Yellow leaf curl")
            .replace("Tomato_mosaic_virus", "Mosaic virus").replace("_", " ").strip())
    return f"{crop} – {cond[:1].upper() + cond[1:]}"


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# ------------------------------------------------------------------ log parsing
ARGS = re.compile(r"args: \{.*'stage': '(\w+)'.*'limit': (\w+).*'resume': (\w+)")
EPOCH = re.compile(r"epoch (\d+) done .*val_acc ([\d.]+)")
STEP = re.compile(r"ep (\d+) step (\d+)/(\d+) .* acc ([\d.]+)")
STAGE1 = re.compile(r"Stage 1 done: val_acc ([\d.]+)")


def full_runs(log: Path) -> list[dict]:
    """Full-data training runs in a train.log; a '--stage 2 --resume' run continues the previous one."""
    runs, cur = [], None
    for line in log.read_text(encoding="utf-8").splitlines():
        if m := ARGS.search(line):
            stage, limit, resume = m.groups()
            if limit != "None":
                cur = None                      # smoke test: ignore
            elif stage == "2" and resume == "True" and cur is not None:
                pass                            # continue the same run
            else:
                cur = {"stage1_val": None, "val": {}, "train": {}, "start": _secs(line), "times": {}}
                runs.append(cur)
        elif cur is None:
            continue
        elif m := STAGE1.search(line):
            cur["stage1_val"] = float(m.group(1))
            cur["stage1_time"] = _secs(line)
        elif m := STEP.search(line):
            ep, step, total, acc = m.groups()
            if step == total:
                cur["train"][int(ep)] = float(acc)
        elif m := EPOCH.search(line):
            cur["val"][int(m.group(1))] = float(m.group(2))
            cur["times"][int(m.group(1))] = _secs(line)
    return [r for r in runs if r["val"]]


def _secs(line: str) -> int:
    h, mi, se = (int(x) for x in line[:8].split(":"))
    return h * 3600 + mi * 60 + se


def baseline_times(log: Path) -> dict[int, float]:
    """Minutes since the start of the last full baseline run, per finished epoch."""
    start, times = None, {}
    for line in log.read_text(encoding="utf-8").splitlines():
        if "SmallCNN from scratch" in line and "'limit': None" in line:
            start, times = _secs(line), {}
        elif start is not None and (m := re.search(r"epoch (\d+)/\d+ done", line)):
            times[int(m.group(1))] = (_secs(line) - start) / 60
    return times


def ci95(acc: float, n: int) -> float:
    return 1.96 * math.sqrt(acc * (1 - acc) / n)


# ------------------------------------------------------------------ figures
def training_curves(v2: dict, baseline: dict | None) -> None:
    panels = [("EfficientNet-B0 fine-tuning (v2, stage 2)", v2["train"], v2["val"])]
    if baseline:
        h = baseline["history"]
        panels.append(("Small CNN from scratch (baseline)",
                       {r["epoch"]: r["train_acc"] for r in h}, {r["epoch"]: r["val_acc"] for r in h}))
    fig, axes = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 3.8), squeeze=False)
    for ax, (title, train, val) in zip(axes[0], panels):
        for data, color, label in ((train, BLUE, "Training"), (val, ORANGE, "Validation")):
            xs = sorted(data)
            ax.plot(xs, [100 * data[x] for x in xs], color=color, marker="o", markersize=5, label=label)
        best = max(val, key=val.get)
        ax.annotate(f"best {100 * val[best]:.1f}%", (best, 100 * val[best]), xytext=(0, -18),
                    textcoords="offset points", ha="center", color=TEXT, fontsize=9)
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(sorted(val))
        ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "training_curves.png")
    plt.close(fig)


def per_class_f1(m1: dict, m2: dict) -> None:
    def f1(m):
        cm = np.array(m["confusion_matrix"])
        tp = np.diag(cm)
        p, r = tp / np.maximum(cm.sum(0), 1), tp / cm.sum(1)
        return 2 * p * r / np.maximum(p + r, 1e-9)

    a, b, names = f1(m1), f1(m2), m2["class_names"]
    order = np.argsort(b)[::-1]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.5, 10))
    for yi, i in zip(y, order):
        ax.plot([100 * a[i], 100 * b[i]], [yi, yi], color=GRID, linewidth=2, zorder=1)
    ax.scatter(100 * a[order], y, color=GRAY, s=36, zorder=2, label="v1 (first model)")
    ax.scatter(100 * b[order], y, color=BLUE, s=36, zorder=3, label="v2 (more photos for hard classes)")
    ax.set_yticks(y, [short(names[i]) for i in order], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("F1 score on the test set (%)")
    ax.set_xlim(min(90, 100 * min(a.min(), b.min()) - 1), 100.5)
    ax.set_title("Per-class F1: v1 vs v2 (same 2,244 test photos)", pad=28)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=9, borderaxespad=0.3)
    fig.savefig(FIG / "per_class_f1.png")
    plt.close(fig)


def confusion(m: dict) -> None:
    cm = np.array(m["confusion_matrix"])
    rows = cm / cm.sum(1, keepdims=True)
    labels = [short(c) for c in m["class_names"]]
    cmap = LinearSegmentedColormap.from_list("blues", SEQ_BLUES)
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(100 * rows, cmap=cmap, norm=PowerNorm(gamma=0.35, vmin=0, vmax=100))
    for t in range(len(cm)):
        for p in range(len(cm)):
            if t != p and cm[t, p]:
                ax.text(p, t, str(cm[t, p]), ha="center", va="center", fontsize=6.5, color=TEXT, weight="bold")
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.grid(False)
    ax.set_title(f"Confusion matrix (v2, test set, {m['accuracy']:.2%} accuracy). "
                 "Numbers = misclassified photos")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1, 5, 20, 50, 100])
    cb.set_label("Share of the true class (%)", color=TEXT2)
    cb.outline.set_visible(False)
    fig.savefig(FIG / "confusion_matrix.png")
    plt.close(fig)


def learning_speed(v2: dict, baseline: dict, base_times: dict[int, float]) -> None:
    """Validation accuracy against wall-clock training time on the same laptop CPU."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    t0 = v2["start"]
    xs = [(v2["stage1_time"] - t0) / 60] + [(v2["times"][e] - t0) / 60 for e in sorted(v2["val"])]
    ys = [100 * v2["stage1_val"]] + [100 * v2["val"][e] for e in sorted(v2["val"])]
    ax.plot(xs, ys, color=BLUE, marker="o", markersize=5, label="EfficientNet-B0, pretrained + fine-tuned")
    h = {r["epoch"]: r["val_acc"] for r in baseline["history"]}
    bx = [base_times[e] for e in sorted(h) if e in base_times]
    by = [100 * h[e] for e in sorted(h) if e in base_times]
    ax.plot(bx, by, color=ORANGE, marker="o", markersize=5, label="Small CNN, trained from scratch")
    ax.annotate(f"{ys[0]:.1f}% after {xs[0]:.0f} min", (xs[0], ys[0]), xytext=(8, -18),
                textcoords="offset points", fontsize=9, color=TEXT)
    ax.annotate(f"{by[-1]:.1f}% after {bx[-1]:.0f} min", (bx[-1], by[-1]), xytext=(-8, -18),
                textcoords="offset points", ha="right", fontsize=9, color=TEXT)
    ax.set_xlabel("Training time on a laptop CPU (minutes)")
    ax.set_ylabel("Validation accuracy (%)")
    ax.set_ylim(45, 101)
    ax.set_title("How fast each model learns")
    ax.legend(loc="lower right")
    fig.savefig(FIG / "learning_speed.png")
    plt.close(fig)


def field_comparison(m2: dict, baseline: dict, field: dict) -> None:
    """Lab test vs real field photos, for both models (same units, one axis)."""
    by_name = {m["model"].split(" (")[0]: m for m in field["models"]}
    eff, base = by_name.get("EfficientNet-B0 fine-tuned"), by_name.get("Small CNN from scratch")
    if not eff or not base:
        return
    models = ["Small CNN\nfrom scratch", "EfficientNet-B0\nfine-tuned"]
    lab = [100 * baseline["test_accuracy"], 100 * m2["accuracy"]]
    fld = [100 * base["accuracy"], 100 * eff["accuracy"]]
    n_lab, n_fld = m2["num_images"], eff["num_images"]
    y = np.arange(len(models))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for off, vals, n, color, label in ((-h / 2, lab, n_lab, GRAY, f"Lab photos (PlantVillage test, {n_lab:,})"),
                                       (h / 2, fld, n_fld, BLUE, f"Field photos (PlantDoc test, {n_fld})")):
        errs = [100 * ci95(v / 100, n) for v in vals]
        ax.barh(y + off, vals, height=h - 0.04, color=color, label=label, xerr=errs,
                error_kw={"ecolor": TEXT2, "capsize": 3, "lw": 1})
        for yi, v, e in zip(y + off, vals, errs):
            ax.text(v + e + 1.5, yi, f"{v:.1f}%", va="center", fontsize=9, color=TEXT)
    ax.axvline(100 / 38, color=TEXT2, linewidth=1, linestyle=":")
    ax.text(100 / 38 + 1, -0.47, "random guess (2.6%)", fontsize=8, color=TEXT2, va="center")
    ax.set_yticks(y, models, fontsize=9)
    ax.set_ylim(len(models) - 0.45, -0.6)
    ax.set_xlim(0, 112)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Accuracy, exact condition (%), 95% confidence interval")
    ax.set_title("Lab photos vs real field photos")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.36), ncol=2, fontsize=9)
    fig.savefig(FIG / "field_test.png")
    plt.close(fig)


def model_comparison(m1: dict, m2: dict, baseline: dict | None) -> None:
    rows = []
    if baseline:
        rows.append(("Small CNN from scratch\n(1.2M params, 128 px)", baseline["test_accuracy"],
                     baseline["num_test_images"]))
    rows += [("EfficientNet-B0 fine-tuned v1\n(pretrained, 224 px)", m1["accuracy"], m1["num_images"]),
             ("EfficientNet-B0 fine-tuned v2\n(+ photos for hard classes)", m2["accuracy"], m2["num_images"])]
    fig, ax = plt.subplots(figsize=(7.5, 0.9 * len(rows) + 1.4))
    y = np.arange(len(rows))
    vals = [100 * r[1] for r in rows]
    errs = [100 * ci95(r[1], r[2]) for r in rows]
    colors = [GRAY] * (len(rows) - 2) + [BLUE, BLUE] if baseline else [BLUE] * len(rows)
    ax.barh(y, vals, height=0.55, color=colors, xerr=errs, error_kw={"ecolor": TEXT2, "capsize": 3, "lw": 1})
    for yi, v, e in zip(y, vals, errs):
        mistakes = round((100 - v) / 100 * rows[int(yi)][2])
        ax.text(v + e + 1.5, yi, f"{v:.1f}%  (±{e:.1f})\n{mistakes} mistakes", va="center", fontsize=9, color=TEXT)
    ax.set_yticks(y, [r[0] for r in rows], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Test accuracy (%), 95% confidence interval")
    ax.set_title("Test accuracy on the same 2,244 photos")
    ax.grid(axis="y", visible=False)
    fig.savefig(FIG / "model_comparison.png")
    plt.close(fig)


def confidence_tradeoff(conf: dict) -> None:
    rows = sorted(conf["test_other_thresholds"] + [conf["test"]], key=lambda r: r["threshold"])
    t = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    series = (("answered_confidently", BLUE, "Photos answered confidently"),
              ("accuracy_when_confident", ORANGE, "Accuracy of confident answers"),
              ("mistakes_flagged", AQUA, "Mistakes flagged as \"not confident\""))
    for key, color, label in series:
        ax.plot(t, [100 * r[key] for r in rows], color=color, marker="o", markersize=5, label=label)
    ax.axvline(conf["threshold"], color=TEXT2, linewidth=1, linestyle="--")
    ax.text(conf["threshold"], 3, f" chosen threshold {conf['threshold']:.2f}", color=TEXT2, fontsize=9)
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("%")
    ax.set_ylim(0, 105)
    ax.set_title("\"Not confident\" threshold: trade-off on the test set")
    ax.legend(loc="center right", fontsize=9)
    fig.savefig(FIG / "confidence_threshold.png")
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    m2, m1 = load(REPORTS / "metrics.json"), load(REPORTS / "v1" / "metrics.json")
    conf, baseline = load(REPORTS / "confidence.json"), load(REPORTS / "baseline_cnn.json")
    runs = full_runs(ROOT / "logs" / "train.log")
    if not runs:
        raise SystemExit("No full training run found in logs/train.log")
    training_curves(runs[-1], baseline)
    if m1:
        per_class_f1(m1, m2)
        model_comparison(m1, m2, baseline)
    if baseline and (ROOT / "logs" / "baseline.log").exists() and runs[-1].get("stage1_time"):
        learning_speed(runs[-1], baseline, baseline_times(ROOT / "logs" / "baseline.log"))
    field = load(REPORTS / "field_test.json")
    if field and baseline:
        field_comparison(m2, baseline, field)
    confusion(m2)
    if conf:
        confidence_tradeoff(conf)
    print(f"Saved figures to {FIG}:", ", ".join(sorted(p.name for p in FIG.glob("*.png"))))
    if not baseline:
        print("(reports/baseline_cnn.json not found yet: baseline curves and bar left out; re-run after baseline_cnn.py)")


if __name__ == "__main__":
    main()
