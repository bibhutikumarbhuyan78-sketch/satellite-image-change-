"""Flask backend: serves the website and exposes /api/detect (uses infer.run)."""
import base64
import io
import os
import re
import time

import numpy as np
from flask import Flask, Response, jsonify, request, send_from_directory
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))

try:
    from infer import run          # loads best_model.pth + train_mean_std.npz
    LOAD_ERROR = None
except Exception as e:             # the site still opens so the project pages can be shown
    run, LOAD_ERROR = None, f"{type(e).__name__}: {e}"
    print("\n*** MODEL NOT LOADED:", LOAD_ERROR)
    print("*** Put best_model.pth in this folder and restart.\n")

app = Flask(__name__, static_folder=os.path.join(HERE, "static"))
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024   # 60 MB upload limit

# Only these files can be viewed in the website's Code section.
SOURCE = {"index.html": "static/index.html", "server.py": "server.py", "infer.py": "infer.py",
          "intensity.py": "intensity.py", "model.py": "model.py"}


def regions_from(color):
    """List every changed region (class, pixel area, bounding box) from the classified image."""
    arr = np.asarray(color)
    cls = np.zeros(arr.shape[:2], np.uint8)
    cls[(arr[..., 0] == 255) & (arr[..., 1] == 255)] = 1   # small  (yellow)
    cls[(arr[..., 0] == 255) & (arr[..., 1] == 165)] = 2   # medium (orange)
    cls[(arr[..., 0] == 255) & (arr[..., 1] == 0)] = 3     # big    (red)
    lab, _ = ndimage.label(cls > 0)
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        m = lab[sl] == i
        out.append({
            "id": i, "cls": int(np.bincount(cls[sl][m]).argmax()), "area": int(m.sum()),
            "x": int(sl[1].start), "y": int(sl[0].start),
            "w": int(sl[1].stop - sl[1].start), "h": int(sl[0].stop - sl[0].start),
        })
    return sorted(out, key=lambda r: -r["area"])[:300]


def read_summary(summary):
    """Pull the numbers out of the summary text written by infer.run."""
    pct = re.search(r"Changed area: ([\d.]+)%", summary)
    cnt = re.search(r"small: (\d+), medium: (\d+), big: (\d+)", summary)
    if pct is None or cnt is None:
        raise ValueError("Unexpected summary text from infer.run")
    small, medium, big = (int(v) for v in cnt.groups())
    return float(pct.group(1)), small, medium, big


def to_data_url(img):
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


@app.after_request
def allow_local_frontend(resp):
    """Lets the page run on another local port (for example 5500) while Flask runs on 5000."""
    origin = request.headers.get("Origin", "")
    if origin.startswith(("http://127.0.0.1:", "http://localhost:")):
        resp.headers["Access-Control-Allow-Origin"] = origin
    return resp


@app.get("/")
def home():
    return send_from_directory(os.path.join(HERE, "static"), "index.html")


@app.get("/api/health")
def health():
    return jsonify(status="ok", model_loaded=run is not None, error=LOAD_ERROR)


@app.get("/api/source/<name>")
def source(name):
    if name not in SOURCE:
        return jsonify(error="File not found"), 404
    with open(os.path.join(HERE, SOURCE[name]), encoding="utf-8") as f:
        return Response(f.read(), mimetype="text/plain; charset=utf-8")


@app.post("/api/detect")
def detect():
    if run is None:
        return jsonify(error=f"Model not loaded ({LOAD_ERROR}). "
                             "Put best_model.pth in the change_app folder and restart the server."), 503
    try:
        img_a = Image.open(request.files["image_a"].stream).convert("RGB")
        img_b = Image.open(request.files["image_b"].stream).convert("RGB")
    except Exception:
        return jsonify(error="Upload two valid image files (PNG or JPG)."), 400

    form = request.form
    try:
        t0 = time.time()
        mask, color, overlay, summary = run(
            img_a, img_b,
            threshold=float(form.get("threshold", 0.5)),
            low_pct=int(form.get("low_pct", 33)),
            high_pct=int(form.get("high_pct", 66)),
            min_pixels=int(form.get("min_pixels", 20)),
        )
        secs = round(time.time() - t0, 2)
        pct, small, medium, big = read_summary(summary)
    except Exception as e:
        return jsonify(error=f"Model error: {e}"), 500

    return jsonify(
        image_a=to_data_url(img_a), mask=to_data_url(mask),
        classified=to_data_url(color), overlay=to_data_url(overlay),
        regions=regions_from(color),
        stats={"percent": pct, "small": small, "medium": medium, "big": big,
               "width": img_a.width, "height": img_a.height, "seconds": secs},
    )


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)