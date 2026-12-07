import json
from pathlib import Path
from uuid import uuid4
from flask import Blueprint, current_app, jsonify, render_template, request
from werkzeug.utils import secure_filename
from . import history

bp = Blueprint("main", __name__)
ALLOWED = {"png", "jpg", "jpeg", "webp"}
BASE = Path(__file__).resolve().parents[1]
_predictor = None


def predictor():
    global _predictor
    if _predictor is None:
        from .inference import DefectPredictor  # imported lazily (loads PyTorch)
        _predictor = DefectPredictor()
    return _predictor


def _read_json(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return {}


def _out():
    d = Path(current_app.config["OUTPUT_FOLDER"])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _with_urls(items):
    return [dict(i, thumb=f"/outputs/{i['thumb']}") for i in items]


@bp.get("/")
def index():
    p = predictor()
    metrics = _read_json(BASE / "models" / "metrics.json")
    cfg = p.config if p.ready else {}
    return render_template(
        "index.html",
        model_ready=p.ready,
        metrics=metrics,
        category=cfg.get("category", "bottle"),
        image_size=cfg.get("image_size", 256),
        history=_with_urls(history.load(_out())),
    )


@bp.post("/api/predict")
def api_predict():
    uploaded = request.files.get("image")
    if not uploaded or not uploaded.filename:
        return jsonify(error="Please select an image to inspect."), 400
    ext = uploaded.filename.rsplit(".", 1)[-1].lower() if "." in uploaded.filename else ""
    if ext not in ALLOWED:
        return jsonify(error="Upload a PNG, JPG, JPEG or WEBP image."), 400

    uid = uuid4().hex
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    saved = upload_dir / secure_filename(f"{uid}.{ext}")
    uploaded.save(saved)
    try:
        r = predictor().predict(saved)
    except Exception as exc:  # e.g. model not trained yet / unreadable image
        return jsonify(error=str(exc)), 400

    out = _out()
    names = {}
    for key in ("original", "overlay", "heatmap"):
        names[key] = f"{uid}_{key}.png"
        r[key].save(out / names[key])
    thumb = r["original"].copy()
    thumb.thumbnail((96, 96))
    thumb_name = f"{uid}_thumb.png"
    thumb.save(out / thumb_name)

    entry = history.add(out, {
        "id": uid,
        "thumb": thumb_name,
        "defective": r["defective"],
        "defect_type": r["defect_type"],
        "confidence": round(r["confidence"], 3),
        "anomaly_score": round(r["anomaly_score"], 3),
    })
    return jsonify(
        id=uid,
        defective=r["defective"],
        prediction=r["prediction"],
        defect_type=r["defect_type"],
        confidence=r["confidence"],
        anomaly_score=r["anomaly_score"],
        raw_score=r["score"],
        threshold=r["threshold"],
        bbox=r["bbox"],
        images={k: f"/outputs/{v}" for k, v in names.items()},
        entry=dict(entry, thumb=f"/outputs/{thumb_name}"),
        filename=uploaded.filename,
    )


@bp.get("/api/history")
def api_history():
    return jsonify(items=_with_urls(history.load(_out())))
