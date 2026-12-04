"""Build the static version of the Gela website into docs/ (runs fully in the browser, no server).

The trained model is exported to ONNX and run with ONNX Runtime Web. The exported graph returns
  * probs: the 38 class probabilities
  * cams:  a 38 x 7 x 7 class activation map for every class
For EfficientNet-B0 (global average pooling, then one linear layer) the Grad-CAM weights of a class are exactly
its classifier weights divided by 49, so CAM = ReLU(W_c . features) is the same heatmap the server's Grad-CAM draws.

    python build_static_site.py
    python -m http.server 8000 --directory docs     -> http://127.0.0.1:8000  (test it locally)

docs/ can then be published as a static Hugging Face Space (deploy/push_space.py) or with GitHub Pages.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import MODEL_DIR, ROOT, eval_transform, load_checkpoint  # noqa: E402
from inference import load_threshold  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from PIL import Image  # noqa: E402

DOCS = ROOT / "docs"
STATIC = ROOT / "website" / "static"


class WebModel(nn.Module):
    """Wraps the classifier so one forward pass gives probabilities and class activation maps."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x):
        feats = self.model.forward_features(x)                    # (1, 1280, 7, 7)
        probs = self.model.forward_head(feats).softmax(1)          # (1, 38)
        w = self.model.get_classifier().weight                     # (38, 1280)
        cams = torch.relu(w @ feats.flatten(2))                    # (1, 38, 49)
        return probs, cams.reshape(1, w.shape[0], feats.shape[2], feats.shape[3])


def export_onnx(model: nn.Module, path: Path) -> None:
    web = WebModel(model).eval()
    dummy = torch.zeros(1, 3, 224, 224)
    kwargs = dict(input_names=["image"], output_names=["probs", "cams"], opset_version=17)
    try:
        torch.onnx.export(web, dummy, str(path), dynamo=False, **kwargs)
    except Exception as first:  # noqa: BLE001  (newer PyTorch may only have the dynamo exporter)
        print(f"Classic ONNX export failed ({type(first).__name__}: {first}); trying the new exporter")
        try:
            torch.onnx.export(web, (dummy,), str(path), dynamo=True, external_data=False, **kwargs)
        except ImportError as e:
            raise SystemExit("The new ONNX exporter needs two packages. Install them, then run this again:\n"
                             "  .\\.venv\\Scripts\\python.exe -m pip install onnx onnxscript") from e


@torch.no_grad()
def self_check(model: nn.Module) -> None:
    """The wrapper must give exactly the model's own answer on a real photo."""
    photo = sorted((ROOT / "examples").glob("*.jpg"))[0]
    x = eval_transform()(Image.open(photo).convert("RGB")).unsqueeze(0)
    ref = model(x).softmax(1)
    probs, cams = WebModel(model)(x)
    assert torch.allclose(ref, probs, atol=1e-5), "wrapper probabilities differ from the model"
    assert cams.shape == (1, ref.shape[1], 7, 7)
    print(f"self-check OK on {photo.name}: top class index {int(probs.argmax())} at {float(probs.max()):.1%}")


def main() -> None:
    model, class_names = load_checkpoint(MODEL_DIR / "best.pt")
    self_check(model)

    if DOCS.exists():
        shutil.rmtree(DOCS)
    (DOCS / "model").mkdir(parents=True)
    onnx_path = DOCS / "model" / "gela.onnx"
    export_onnx(model, onnx_path)
    print(f"ONNX model: {onnx_path} ({onnx_path.stat().st_size / 1e6:.1f} MB)")

    # page files: same as the server version, with relative links and static mode switched on
    for name in ("styles.css", "app.js", "i18n.js", "web-inference.js"):
        shutil.copy(STATIC / name, DOCS / name)
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    html = html.replace('href="/static/styles.css"', 'href="styles.css"')
    html = html.replace('<script type="module" src="/static/app.js"></script>',
                        '<script>window.GELA_STATIC = true;</script>\n  <script type="module" src="app.js"></script>')
    assert "window.GELA_STATIC" in html, "index.html changed: update build_static_site.py"
    (DOCS / "index.html").write_text(html, encoding="utf-8")

    shutil.copytree(ROOT / "examples", DOCS / "examples")
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
    info = {
        "classes": class_names,
        "threshold": load_threshold(),
        "examples": sorted(p.name for p in (DOCS / "examples").glob("*.jpg")),
        "accuracy": metrics["accuracy"], "macro_f1": metrics["macro_f1"], "num_test_images": metrics["num_images"],
    }
    (DOCS / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")   # GitHub Pages: serve files as they are
    print(f"Static site ready in {DOCS}")
    print("Test it:  .\\.venv\\Scripts\\python.exe -m http.server 8000 --directory docs   -> http://127.0.0.1:8000")


if __name__ == "__main__":
    main()
