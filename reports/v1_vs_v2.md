# Model v1 vs v2

Both models were scored on the **same 2,244 test photos** (`data/manifests/test.csv` is identical to `data/manifests_v1/test.csv`).

| | v1 | v2 |
|---|---|---|
| Training photos (train + val) | 11,041 | 12,597 |
| Extra photos for the 4 weakest classes | no | yes, up to 800 each |
| Random erasing augmentation | no | yes (p = 0.3) |
| **Test accuracy** | **98.80% ± 0.45%** | **98.80% ± 0.45%** |
| Macro F1 | 0.988 | 0.988 |
| Test mistakes | 27 | 27 |
| Lowest per-class F1 | 0.932 (Tomato late blight) | 0.957 (Tomato target spot) |
| "Not confident" threshold | 0.581 | 0.541 |
| Accuracy when confident (test) | 99.59% | 99.72% |
| Mistakes flagged as "not confident" (test) | 67% | 78% |

## Per-class F1 for the boosted classes

| Class | v1 | v2 |
|---|---|---|
| Tomato late blight | 0.932 | 0.983 |
| Tomato early blight | 0.958 | 0.975 |
| Corn northern leaf blight | 0.951 | 0.966 |
| Corn gray leaf spot | 0.966 | 0.984 |

## What this shows

- Extra photos fixed the classes they were added to: all four improved clearly.
- Overall accuracy did not change. The mistakes moved to other classes (for example grape black rot vs esca,
  raspberry vs cherry healthy). With only ~60 test photos per class, a change of 1–2 photos moves a class's F1
  by 1–3 points, so these shifts are within normal variation.
- v2 is the better model to use: its weakest class is stronger, its confidence is more reliable (more mistakes are
  flagged and confident answers are more accurate), and it gets every Grad-CAM example right.
- Random erasing did not remove the background shortcut on the black-background corn rust photos: Grad-CAM still
  highlights the black edge there. This is a known bias of PlantVillage and is listed as a limitation.

v1 is kept as `models/best_v1.pt` with its results in `reports/v1/`.
