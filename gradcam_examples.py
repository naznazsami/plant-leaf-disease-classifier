"""Save Grad-CAM heatmaps for sample test photos to reports/gradcam/.

Each output image shows the photo (as the model sees it) next to the heatmap, with the true and
predicted class in the file name. One photo per class by default.

    python gradcam_examples.py                 # one test photo per class (38 images)
    python gradcam_examples.py --per-class 2
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import IMAGE_ROOT, ROOT, read_manifest  # noqa: E402
from inference import LeafClassifier, _model_view  # noqa: E402

from PIL import Image, ImageDraw  # noqa: E402


def side_by_side(photo: Image.Image, heat: Image.Image, caption: str) -> Image.Image:
    s = heat.size[0]
    canvas = Image.new("RGB", (2 * s + 12, s + 40), "white")
    canvas.paste(_model_view(photo, s), (0, 40))
    canvas.paste(heat, (s + 12, 40))
    ImageDraw.Draw(canvas).text((6, 12), caption, fill="black")
    return canvas


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--size", type=int, default=320)
    args = ap.parse_args()

    clf = LeafClassifier()
    by_class: dict[int, list[str]] = {}
    for path, label in read_manifest("test"):
        by_class.setdefault(label, []).append(path)

    out = ROOT / "reports" / "gradcam"
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    n_ok = n = 0
    for label, paths in sorted(by_class.items()):
        for path in rng.sample(paths, min(args.per_class, len(paths))):
            with Image.open(IMAGE_ROOT / path) as im:
                photo = im.convert("RGB")
            pred = clf.predict(photo, k=1)
            heat = clf.gradcam(photo, size=args.size)
            ok = pred.class_name == clf.class_names[label]
            n += 1
            n_ok += ok
            caption = (f"true: {clf.labels[label]}   |   predicted: {pred.label} ({pred.probability:.0%})"
                       f"{'' if ok else '   WRONG'}")
            name = f"{label:02d}_{'ok' if ok else 'WRONG'}_{Path(path).stem}.jpg"
            caption = caption.replace(" — ", " - ")  # the default PIL font has no em dash
            side_by_side(photo, heat, caption).save(out / name, quality=90)
            print(f"  {name}")
    print(f"Saved {n} images to {out} ({n_ok}/{n} predicted correctly)")


if __name__ == "__main__":
    main()
