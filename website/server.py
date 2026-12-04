"""Gela: the plant leaf checker website.

A small FastAPI server: it serves the page in website/static/ and one JSON API that runs the model.

    python website/server.py            -> open http://127.0.0.1:7860
    python website/server.py --open     -> also opens it in your browser
    PORT=8000 python website/server.py  -> another port
    HOST=0.0.0.0 python website/server.py   (for hosting, e.g. Hugging Face Spaces)

API
    GET  /api/info      model facts for the page (accuracy, classes, threshold, sample photos)
    POST /api/predict   form field "image" (a photo)  ->  diagnosis + photo and heatmap as data URLs
"""
from __future__ import annotations

import base64
import io
import json
import os
import socket
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from inference import LeafClassifier, _model_view  # noqa: E402

import uvicorn  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from PIL import Image, ImageOps, UnidentifiedImageError  # noqa: E402

MAX_BYTES = 12 * 1024 * 1024
VIEW_SIZE = 448

CLF = LeafClassifier()
EXAMPLES_DIR = ROOT / "examples"


def _metrics() -> dict:
    path = ROOT / "reports" / "metrics.json"
    if not path.exists():
        return {}
    m = json.loads(path.read_text(encoding="utf-8"))
    return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "num_test_images": m["num_images"]}


INFO = {
    "classes": CLF.class_names,
    "threshold": CLF.threshold,
    "examples": sorted(p.name for p in EXAMPLES_DIR.glob("*.jpg")),
    **_metrics(),
}

app = FastAPI(title="Gela plant leaf checker", docs_url=None, redoc_url=None)


def _data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@app.get("/api/info")
def info() -> dict:
    return INFO


@app.post("/api/predict")
async def predict(image: UploadFile = File(...)) -> dict:
    data = await image.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "too_large")
    try:
        img = Image.open(io.BytesIO(data))
        img = ImageOps.exif_transpose(img).convert("RGB")  # phone photos: respect the rotation flag
    except (UnidentifiedImageError, OSError):
        raise HTTPException(415, "not_an_image")
    if min(img.size) < 32:
        raise HTTPException(422, "too_small")

    pred = CLF.predict(img, k=5)
    return {
        "class_name": pred.class_name,
        "probability": pred.probability,
        "confident": pred.confident,
        "threshold": pred.threshold,
        "top": [{"class_name": c, "probability": p} for c, _, p in pred.top],
        "photo": _data_url(_model_view(img, VIEW_SIZE)),
        "heatmap": _data_url(CLF.gradcam(img, size=VIEW_SIZE)),
    }


@app.get("/examples/{name}")
def example(name: str):
    path = (EXAMPLES_DIR / name).resolve()
    if path.parent != EXAMPLES_DIR.resolve() or path.suffix.lower() != ".jpg" or not path.exists():
        raise HTTPException(404)
    return FileResponse(path)


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html")


app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


def _free_port(host: str, start: int) -> int:
    for port in range(start, start + 20):
        with socket.socket() as s:
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    raise SystemExit(f"No free port between {start} and {start + 19}")


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = _free_port(host, int(os.environ.get("PORT", 7860)))
    url = f"http://{'127.0.0.1' if host == '0.0.0.0' else host}:{port}"
    print(f"\n  Gela is running: open {url}\n  Stop it with Ctrl+C.\n")
    if "--open" in sys.argv:                      # start_website.bat opens the browser for you
        import threading
        import webbrowser
        threading.Timer(2.0, webbrowser.open, args=[url]).start()
    uvicorn.run(app, host=host, port=port, log_level="warning")
