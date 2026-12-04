# Plant Leaf Disease Image Classifier

Recognises **38 plant leaf conditions** (healthy and diseased leaves of 14 crops) from one photo, by fine-tuning
an ImageNet-pretrained **EfficientNet-B0** on the [PlantVillage dataset](https://huggingface.co/datasets/mohanty/PlantVillage).
It comes with **Gela** (گەڵا, Kurdish for *leaf*), a website in English, Kurdish and Arabic that shows the diagnosis,
where the model looked, and when it is not sure.

**By Naznaz Sami and Asia Ihsan.** Everything was trained on a laptop CPU (Intel i7-1255U, 7.7 GB RAM, no GPU).

**Try it: [huggingface.co/spaces/naznazsami/gela](https://huggingface.co/spaces/naznazsami/gela)**. The model runs in your
browser, so your photo is never uploaded. The first visit downloads the 16 MB model; after that it is cached.

![Gela website](reports/figures/website.png)

## Results at a glance

| | Test accuracy (2,244 lab photos) | Mistakes | Training time (laptop CPU) |
|---|---|---|---|
| Small CNN trained from scratch (baseline) | 98.2% ± 0.5 | 40 | 118 min |
| EfficientNet-B0 fine-tuned, v1 | 98.8% ± 0.5 | 27 | – |
| **EfficientNet-B0 fine-tuned, v2 (final)** | **98.8% ± 0.5** (macro F1 0.988) | **27** | **43 min** |

**On 236 real field photos** ([PlantDoc](#field-test-real-photos)) both models drop sharply, but the pretrained
model holds up **twice as well**: 30.1% vs 14.4% exact condition, 58% vs 34% right crop (random guessing: 2.6%).

* **Pretraining helps most with speed and with harder data.** On clean lab photos a small CNN from scratch gets
  close (98.2%), but it needs almost 3× the training time and makes about 50% more mistakes; the pretrained model
  reaches 96% after only 7 minutes.
* **v2 fixed the weak classes.** Extra photos for the 4 hardest classes raised their F1 (Tomato late blight
  0.93 → 0.98), and more of the remaining mistakes are now flagged as "not sure".
* **The model knows when it is unsure.** With a confidence threshold of 0.54 (chosen on validation photos), it
  answers confidently for 96.8% of test photos and is 99.7% correct on those; 78% of its mistakes get flagged.
* **Honest limits:** Grad-CAM shows that for some corn photos the model partly relies on the black lab
  background, and accuracy drops sharply on real field photos (see [Field test](#field-test-real-photos)).

| | |
|---|---|
| ![Test accuracy](reports/figures/model_comparison.png) | ![Learning speed](reports/figures/learning_speed.png) |

## Contents

1. [Data](#data)
2. [Models and training](#models-and-training)
3. [Results](#results)
4. [Field test: real photos](#field-test-real-photos)
5. [The Gela website](#the-gela-website)
6. [How to run everything](#how-to-run-everything)
7. [Project layout](#project-layout)
8. [Credits and licences](#credits-and-licences)

The three notebooks in [`notebooks/`](notebooks) walk through the same story with tables and figures:
[1. Data](notebooks/01_data.ipynb), [2. Training](notebooks/02_training.ipynb), [3. Results](notebooks/03_results.ipynb).

## Data

* **PlantVillage** (Mohanty et al., 2016): 54,305 colour photos of single leaves on plain lab backgrounds.
* The dataset is a single 2.18 GB zip. Over a slow phone hotspot, `prepare_data.py` reads only the zip's table of
  contents and downloads **just the colour photos it needs**, one by one, with HTTP range requests (`src/remote_zip.py`).
* **Subset used:** up to 300 training and 60 test photos per class, plus up to 800 training photos for the 4
  hardest classes in v2.

| Split | Photos | Used for |
|---|---|---|
| Train | 11,339 | learning |
| Validation | 1,258 | choosing the best epoch and the confidence threshold |
| Test | 2,244 | the final score, used once |

**No leakage.** PlantVillage often has several photos of the same physical leaf. The test photos come from the
dataset's official test list, which keeps each leaf on one side, and the validation photos were split off **by leaf**
(`StratifiedGroupKFold` with the dataset's leaf map). No photo appears in two splits. The exact photo lists are
committed in [`data/manifests/`](data/manifests) (and the v1 lists in `data/manifests_v1/`).

## Models and training

**EfficientNet-B0** (`timm`, `efficientnet_b0.ra_in1k`, about 4.1 M parameters), pretrained on ImageNet, with a new
38-class output layer. Trained in two stages by `train.py`:

1. **New last layer only.** The pretrained network runs once over all photos, its 1,280 features per photo are
   cached, and only the new layer is trained on them (40 passes, AdamW, dropout 0.2, label smoothing 0.1).
   96% validation accuracy in about 7 minutes.
2. **Fine-tuning.** The last 2 of 7 block groups, the final convolution and the classifier are trained for 6 epochs
   with augmentation (random crop, flips, ±15° rotation, colour jitter, random erasing), AdamW with a one-cycle
   schedule (max lr 0.0005) and label smoothing 0.1. The best epoch by validation accuracy is kept (epoch 4).

**Baseline** (`baseline_cnn.py`): a 4-block CNN (about 1.2 M parameters) trained from scratch on the same photos
at 128×128 pixels, 15 epochs.

**v1 → v2.** v1 was weakest on Tomato late blight, Tomato early blight, Corn northern leaf blight and Corn gray
leaf spot. v2 gives those classes up to 800 training photos and adds random erasing; all other classes keep exactly
the same photos and the test set is unchanged. Full comparison: [`reports/v1_vs_v2.md`](reports/v1_vs_v2.md).

![Training curves](reports/figures/training_curves.png)

## Results

All numbers are on the same 2,244 held-out test photos (about 60 per class). The ± is a 95% confidence interval.

* **Accuracy 98.80%, macro F1 0.988.** Every class has F1 ≥ 0.957.
* **The mistakes are between conditions that really look alike:** grape black rot vs. esca, corn northern leaf
  blight vs. gray leaf spot, and healthy leaves of similar crops (raspberry vs. cherry, potato vs. soybean).

| Per-class F1, v1 vs v2 | Confusion matrix (v2) |
|---|---|
| ![Per-class F1](reports/figures/per_class_f1.png) | ![Confusion matrix](reports/figures/confusion_matrix.png) |

**"Not sure" answers.** `calibrate.py` picks the confidence threshold on the validation photos only (the confidence
that 97% of correct validation answers reach) and reports how it does on the test photos:

![Confidence threshold](reports/figures/confidence_threshold.png)

**Where the model looks (Grad-CAM).** `gradcam_examples.py` saves one heatmap per class to
[`reports/gradcam/`](reports/gradcam). For most classes the heat sits on the lesions. For corn common rust it sits
partly on the **black lab background**, a known PlantVillage shortcut that random erasing did not remove.

## Field test: real photos

PlantVillage photos are taken in a lab, so a high score there does not prove the model works in a field.
`field_test.py` downloads the **236 test photos of [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)**
(Singh et al., 2020): leaves cropped from real photos taken in fields and gardens, covering 27 of our 38 classes.
Neither model ever trained on them.

| On 236 PlantDoc field photos | EfficientNet-B0 fine-tuned | Small CNN from scratch |
|---|---|---|
| Exact condition right | **30.1%** (± 5.9) | 14.4% (± 4.5) |
| Right crop | **58.1%** | 34.3% |
| Healthy vs. diseased right | **84.3%** | 78.8% |
| Confident answers ("not sure" threshold 0.54) | 15% of photos, 47% of them right | – |
| Mistakes flagged as "not sure" | **88%** | – |

![Lab vs field photos](reports/figures/field_test.png)

* **This is the main limitation of the project:** a model trained only on lab photos loses most of its accuracy on
  real photos (98.8% → 30%).
* **Pretraining matters much more here than in the lab test.** The two models were nearly equal on lab photos but
  the pretrained one is about twice as accurate on field photos: features learned from 1.2 million varied ImageNet
  photos transfer better than features learned from 11,000 lab photos.
* **The "not sure" threshold does its job:** on field photos the model is rarely confident and flags 88% of its
  mistakes, so the website mostly says "not sure" rather than giving a confident wrong answer.
* Distinctive symptoms transfer best (tomato early and late blight, grape black rot, squash powdery mildew);
  healthy leaves and subtle diseases (septoria, mosaic virus, leaf mold) transfer worst. Per-class numbers are in
  [`reports/field_test.json`](reports/field_test.json) and [notebook 3](notebooks/03_results.ipynb).

**Next step** to make it work on farms: train with field photos too (for example PlantDoc's training split), add
stronger background and lighting augmentation, and crop the leaf before classifying.

## The Gela website

`website/server.py` (FastAPI) serves a hand-made page (`website/static/`):

* upload, drag-and-drop, paste, or take a photo with the phone camera; 8 sample leaves to try;
* the answer first: a **Healthy / Disease found / Not sure** label, crop and condition, and a confidence bar
  with the threshold marked;
* **drag across the photo to reveal the Grad-CAM heatmap**;
* what the condition is and what to do, for all 21 conditions, and the other possibilities;
* **English, Kurdish (Sorani) and Arabic**, right-to-left for Kurdish and Arabic, phone-friendly.

It runs in two ways, from the same page code:

* **Online, in the browser (static site):** `build_static_site.py` exports the model to ONNX and builds `docs/`.
  ONNX Runtime Web runs the model on the visitor's device, so the site needs no server and is hosted free as a
  static Hugging Face Space. For EfficientNet-B0 (global average pooling followed by one linear layer) the
  Grad-CAM weights of a class are exactly its classifier weights divided by 49, so the exported model returns the
  class activation maps directly and the browser draws the same heatmap as the Python server. The browser version
  gives the same answers as the server (for example Potato late blight 96% on the demo photo).
* **Locally with a Python server:** `website/server.py` (FastAPI) runs the model with PyTorch. Double-click
  `start_website.bat` to start it and open it in the browser.


## How to run everything

**Quick demo** (on the computer where the project is set up):

1. Double-click **`start_website.bat`**. The website opens in the browser after a few seconds (it works offline).
2. Click a sample leaf or **Choose a photo**, then drag across the photo to show the heatmap.
3. Or open the online version: [huggingface.co/spaces/naznazsami/gela](https://huggingface.co/spaces/naznazsami/gela).
4. To show the measured accuracy live: `.\.venv\Scripts\python.exe evaluate.py --workers 0` (about 2 minutes).

**Full setup** on a new computer (Windows, Python 3.12, CPU only):

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

.\.venv\Scripts\python.exe website\server.py        # the website, with the committed model: http://127.0.0.1:7860
```

To reproduce the training and results:

```powershell
.\.venv\Scripts\python.exe prepare_data.py --boost-per-class 800   # download the photos (~250 MB)
.\.venv\Scripts\python.exe train.py                # ~45 min: stage 1 + stage 2 -> models/best.pt
.\.venv\Scripts\python.exe evaluate.py             # test accuracy, per-class report -> reports/metrics.json
.\.venv\Scripts\python.exe calibrate.py            # "not sure" threshold -> reports/confidence.json
.\.venv\Scripts\python.exe gradcam_examples.py     # heatmaps -> reports/gradcam/
.\.venv\Scripts\python.exe baseline_cnn.py         # ~2 h: CNN from scratch -> reports/baseline_cnn.json
.\.venv\Scripts\python.exe field_test.py           # real field photos (PlantDoc) -> reports/field_test.json
.\.venv\Scripts\python.exe -m pip install matplotlib
.\.venv\Scripts\python.exe make_plots.py           # all figures -> reports/figures/
```

Useful options: `train.py --stage 2 --resume` continues after a crash; `train.py --limit 200 --epochs 1 --out models/smoke`
is a one-minute smoke test. On a laptop with little free RAM, use `--workers 0` and a smaller `--batch-size`.

**Reproducibility.** `requirements.txt` pins the exact versions; data selection uses seed 42 and training seed 0.
Retraining on CPU should match to within a few tenths of a percent.

**Put the website online** (free static Hugging Face Space):

```powershell
.\.venv\Scripts\python.exe build_static_site.py                 # export to ONNX and build docs/
.\.venv\Scripts\python.exe -m http.server 8000 --directory docs  # optional: test at http://127.0.0.1:8000
.\.venv\Scripts\hf.exe auth login                                # once, with your own "write" token
.\.venv\Scripts\python.exe deploy\push_space.py                  # publish to huggingface.co/spaces/USERNAME/gela
```

## Project layout

```
src/common.py          class names, model, preprocessing, dataset, checkpoints (shared by everything)
src/inference.py       prediction, "not sure" threshold, Grad-CAM
src/remote_zip.py      reads single files out of the remote PlantVillage zip
prepare_data.py        download photos, build train/val/test lists
train.py               two-stage fine-tuning of EfficientNet-B0
evaluate.py            test-set scoring
calibrate.py           confidence threshold for "not sure"
gradcam_examples.py    Grad-CAM heatmaps for one test photo per class
baseline_cnn.py        small CNN trained from scratch (baseline)
field_test.py          test on real field photos (PlantDoc)
make_plots.py          figures for this README
website/               Gela website (HTML/CSS/JS in 3 languages; FastAPI server; in-browser inference)
build_static_site.py   ONNX export + static site in docs/ (the online version)
start_website.bat      double-click: start the website on this computer
notebooks/             1. data, 2. training, 3. results
models/                best.pt (final model), labels.json, baseline_cnn.pt
reports/               metrics, figures, Grad-CAM examples, v1 results
data/manifests/        exact photo lists for each split
deploy/                publish the static site to Hugging Face
```

## Credits and licences

* **PlantVillage:** Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). *Using Deep Learning for Image-Based Plant
  Disease Detection.* Frontiers in Plant Science, 7, 1419. [doi:10.3389/fpls.2016.01419](https://doi.org/10.3389/fpls.2016.01419).
  [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Photos are not included; `prepare_data.py` downloads them.
* **PlantDoc** (field test): Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). *PlantDoc: A
  Dataset for Visual Plant Disease Detection.* CoDS-COMAD 2020. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Photos are not included; `field_test.py` downloads them.
* **ONNX Runtime Web** (MIT) runs the model in the browser.
* **EfficientNet-B0** weights from [timm](https://github.com/huggingface/pytorch-image-models) (Apache 2.0).
* The disease descriptions on the website are general guidance written for this project, not expert advice.
