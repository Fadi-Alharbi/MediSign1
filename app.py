"""
خادم نظام ترجمة لغة الإشارة الطبية

التدفق:
  المتصفح (MediaPipe) يتتبع اليدين والوجه ويقطع الحركة إلى "إشارات"
  (تبدأ عند ظهور اليد وتنتهي عند نزولها أو توقفها) ثم يرسل الإشارة كاملة:
    POST /recognize  → الكلمة + أفضل 3 احتمالات (بنفس كود التدريب sign_core.py)
    POST /compose    → ترتيب الكلمات في جملة عربية صحيحة (sentence.py)
  وضع التدريب:
    POST /samples    → حفظ إشارة مسجلة من الكاميرا كمثال تدريب جديد
    POST /retrain    → إعادة تدريب النموذج بالفيديوهات + العينات المسجلة

التشغيل:  python app.py   ثم افتح http://localhost:5000
"""

import json
import os
import pickle
import threading
import time
import traceback

import numpy as np
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

import sentence
from sign_core import decide, features_from_frames

app = Flask(__name__)
CORS(app)

MODEL_FILE = "models/sign_model.pkl"
LIVE_DIR = "dataset_live"          # عينات مسجلة من الكاميرا
MAX_FRAMES = 400

STATE = {"bundle": None, "loaded_at": None}
TRAIN = {"running": False, "log": [], "started": None, "finished": None, "error": None}


def load_model():
    if not os.path.exists(MODEL_FILE):
        STATE["bundle"] = None
        print("⚠️  النموذج غير موجود — شغّل step1_extract.py ثم step2_train.py")
        return
    with open(MODEL_FILE, "rb") as f:
        bundle = pickle.load(f)
    STATE["bundle"] = bundle
    STATE["loaded_at"] = time.time()
    print(f"✅ النموذج محمّل: {bundle['model_name']} — الكلمات: {bundle['classes']}")


load_model()


def _valid_frames(data):
    frames = data.get("frames") or []
    faces = data.get("faces")
    width = float(data.get("width") or 640)
    height = float(data.get("height") or 480)
    frames = frames[-MAX_FRAMES:]
    if faces is not None:
        faces = faces[-MAX_FRAMES:]
        if len(faces) != len(frames):
            faces = None
    return frames, faces, width, height


def _word_classes(b):
    if not b:
        return []
    return [c for c in b["classes"] if c != b.get("unknown_label")]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/status")
def status():
    b = STATE["bundle"]
    return jsonify({
        "model_loaded": b is not None,
        "classes": _word_classes(b),
        "random_reject_rate": round(b.get("random_reject_rate", 0), 3) if b else None,
        "model_name": b["model_name"] if b else None,
        "honest_accuracy": round(b.get("cv_balanced_acc", 0), 3) if b else None,
        "videos_per_class": b.get("videos_per_class") if b else {},
        "claude": sentence.claude_status(),
        "training": {k: TRAIN[k] for k in ("running", "started", "finished", "error")},
    })


@app.route("/get_classes")
def get_classes():
    return jsonify({"classes": _word_classes(STATE["bundle"])})


@app.route("/recognize", methods=["POST"])
def recognize():
    b = STATE["bundle"]
    if b is None:
        return jsonify({"error": "model_not_loaded"}), 503
    frames, faces, width, height = _valid_frames(request.json or {})
    feat = features_from_frames(frames, width, height, faces)
    if feat is None:
        return jsonify({"accepted": False, "reason": "too_short", "top": []})

    proba = b["model"].predict_proba(feat.reshape(1, -1))[0]
    # "غير معروف" = حركة ليست إشارة (حك الرأس، تعديل الملابس...) → لا نخمّن
    accepted, reason, top = decide(proba, b["model"].classes_, b["classes"],
                                   b.get("unknown_label"))
    return jsonify({"accepted": accepted, "reason": reason, "top": top,
                    "label": top[0]["label"], "confidence": top[0]["confidence"]})


@app.route("/compose", methods=["POST"])
def compose():
    data = request.json or {}
    signs = data.get("signs") or []
    use_claude = bool(data.get("use_claude", True))
    try:
        return jsonify(sentence.compose(signs, use_claude=use_claude))
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


# ─────────────────────────────────────────────────────────────
# وضع التدريب: تسجيل عينات من الكاميرا + إعادة التدريب
# ─────────────────────────────────────────────────────────────
@app.route("/samples", methods=["POST"])
def save_sample():
    data = request.json or {}
    label = (data.get("label") or "").strip()
    if not label or any(ch in label for ch in '/\\:*?"<>|') or label.startswith("."):
        return jsonify({"error": "invalid_label"}), 400
    frames, faces, width, height = _valid_frames(data)
    if features_from_frames(frames, width, height, faces) is None:
        return jsonify({"error": "too_short"}), 400
    folder = os.path.join(LIVE_DIR, label)
    os.makedirs(folder, exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S") + f"-{int(time.time() * 1000) % 1000:03d}.json"
    with open(os.path.join(folder, name), "w", encoding="utf-8") as f:
        json.dump({"label": label, "frames": frames, "faces": faces,
                   "width": width, "height": height}, f)
    counts = {d: len(os.listdir(os.path.join(LIVE_DIR, d)))
              for d in os.listdir(LIVE_DIR) if os.path.isdir(os.path.join(LIVE_DIR, d))}
    return jsonify({"ok": True, "file": name, "live_counts": counts})


@app.route("/samples", methods=["GET"])
def list_samples():
    counts = {}
    if os.path.isdir(LIVE_DIR):
        counts = {d: len(os.listdir(os.path.join(LIVE_DIR, d)))
                  for d in os.listdir(LIVE_DIR) if os.path.isdir(os.path.join(LIVE_DIR, d))}
    return jsonify({"live_counts": counts})


def _run_training():
    import io
    import contextlib
    import step2_train
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            step2_train.main()
        load_model()
        TRAIN["error"] = None
    except Exception as e:
        TRAIN["error"] = str(e)
        traceback.print_exc()
    finally:
        TRAIN["log"] = buf.getvalue().splitlines()[-40:]
        TRAIN["running"] = False
        TRAIN["finished"] = time.time()


@app.route("/retrain", methods=["POST"])
def retrain():
    if TRAIN["running"]:
        return jsonify({"ok": False, "reason": "already_running"}), 409
    TRAIN.update(running=True, started=time.time(), finished=None, error=None, log=[])
    threading.Thread(target=_run_training, daemon=True).start()
    return jsonify({"ok": True})


@app.route("/retrain", methods=["GET"])
def retrain_status():
    return jsonify(TRAIN)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"🌐 افتح المتصفح على: http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
