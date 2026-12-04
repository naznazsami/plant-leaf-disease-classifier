"""Local web demo: upload a leaf photo, get the top-5 predicted conditions and a Grad-CAM heatmap.

    python app.py   ->  open the address it prints (usually http://127.0.0.1:7860)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from common import ROOT  # noqa: E402
from inference import LeafClassifier  # noqa: E402

import gradio as gr  # noqa: E402
from PIL import Image  # noqa: E402

CLF = LeafClassifier()
EXAMPLES = sorted(str(p) for p in (ROOT / "examples").glob("*.jpg"))

metrics_path = ROOT / "reports" / "metrics.json"
ACC_NOTE = ""
if metrics_path.exists():
    m = json.loads(metrics_path.read_text(encoding="utf-8"))
    ACC_NOTE = f" Held-out test accuracy: **{m['accuracy']:.2%}** on {m['num_images']:,} images."


def predict(image: Image.Image | None):
    if image is None:
        return {}, "", None
    pred = CLF.predict(image)
    scores = {label: p for _, label, p in pred.top}
    if pred.confident:
        status = f"### ✅ {pred.label}\nConfidence {pred.probability:.0%}"
    else:
        status = (f"### ⚠️ Not confident\nBest guess: **{pred.label}** ({pred.probability:.0%}), below the "
                  f"{pred.threshold:.0%} threshold. The photo may not show one of the 38 known leaf conditions, "
                  "or it may be blurry, dark or cluttered. Try a clear photo of a single leaf on a plain background.")
    return scores, status, CLF.gradcam(image)


with gr.Blocks(title="Plant Leaf Disease Classifier") as demo:
    gr.Markdown(
        "# Plant Leaf Disease Classifier\n"
        "EfficientNet-B0 fine-tuned on PlantVillage: 38 healthy and diseased leaf classes across 14 crops."
        f"{ACC_NOTE}\n\n"
        "*Trained on single leaves photographed in a lab on plain backgrounds. Photos taken in the field "
        "with cluttered backgrounds, or crops and diseases outside the 38 classes, may be misclassified.*"
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="pil", label="Leaf photo")
            btn = gr.Button("Classify", variant="primary")
        with gr.Column():
            status = gr.Markdown()
            out = gr.Label(num_top_classes=5, label="Top 5 predictions")
            heat = gr.Image(label="Where the model looked (Grad-CAM)", interactive=False)
    outputs = [out, status, heat]
    btn.click(predict, inp, outputs, api_name="predict")
    inp.upload(predict, inp, outputs)
    if EXAMPLES:
        gr.Examples(EXAMPLES, inp, outputs, fn=predict, cache_examples=False)

if __name__ == "__main__":
    # No fixed port: Gradio uses 7860 if free, otherwise the next free one, and prints the address.
    demo.launch(server_name="127.0.0.1")
