import numpy as np
import pickle
import os
from collections import deque
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

MODEL_FILE  = "models/sign_model.pkl"
SCALER_FILE = "models/scaler.pkl"

CONFIDENCE_THRESHOLD  = 0.40   # أدنى حد للثقة
FRAMES_TO_CAPTURE     = 30    # نافذة انزلاقية
MIN_FRAMES_TO_PREDICT = 5     # انتظار 5 إطارات قبل أول تنبؤ
SMOOTH_FRAMES         = 5     # smoothing queue: تصويت على آخر 5 تنبؤات

LABEL_DETECTING = "جاري التعرف..."
LABEL_NOTHING   = "لا شيء"
LABEL_NO_HAND   = "لا توجد يد في الكاميرا"

MOTION_LABELS    = {"الم"}
MOTION_ZC_THRESH = 0.08

FINGER_LANDMARKS = {
    'thumb':  [1, 2, 3, 4], 'index':  [5, 6, 7, 8],
    'middle': [9, 10, 11, 12], 'ring': [13, 14, 15, 16],
    'pinky':  [17, 18, 19, 20],
}
FINGER_NAMES = list(FINGER_LANDMARKS.keys())
WRIST_IDX    = 0

user_buffers = {}

if os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE):
    with open(MODEL_FILE, 'rb') as f:
        model_data = pickle.load(f)
    with open(SCALER_FILE, 'rb') as f:
        scaler = pickle.load(f)
    model        = model_data['model']
    classes      = model_data['classes']
    FEATURE_SIZE = model_data.get('feature_size', 533)
    print(f"✅ النموذج محمّل — الفئات: {classes} — ميزات: {FEATURE_SIZE}")
else:
    model, scaler, classes = None, None, []
    FEATURE_SIZE = 533
    print("⚠️  النموذج غير موجود!")


def angle(a, b, c):
    ba, bc = a - b, c - b
    ma, mb = np.linalg.norm(ba), np.linalg.norm(bc)
    if ma < 1e-8 or mb < 1e-8:
        return 180.0
    return np.degrees(np.arccos(np.clip(np.dot(ba, bc) / (ma * mb), -1.0, 1.0)))


def one_hand_features(lm_json):
    pts = np.array([[l['x'], l['y'], l['z']] for l in lm_json])
    w   = pts[WRIST_IDX]

    ca = np.array([angle(pts[FINGER_LANDMARKS[fn][0]],
                         pts[FINGER_LANDMARKS[fn][1]],
                         pts[FINGER_LANDMARKS[fn][3]]) / 180.0
                   for fn in FINGER_NAMES])

    cr = []
    for fn in FINGER_NAMES:
        idx = FINGER_LANDMARKS[fn]
        tw = np.linalg.norm(pts[idx[3]] - w)
        mw = np.linalg.norm(pts[idx[0]] - w)
        if mw < 1e-8:
            cr.append(0.0)
            continue
        fl  = sum(np.linalg.norm(pts[idx[i+1]] - pts[idx[i]]) for i in range(3))
        md  = mw + fl
        cr.append(1.0 - np.clip(tw / (md if md > 1e-8 else 1.0), 0, 1))
    cr = np.array(cr)

    ref = np.linalg.norm(pts[9] - w)
    ref = ref if ref > 1e-8 else 1.0
    fd  = np.array([np.linalg.norm(pts[FINGER_LANDMARKS[fn][3]] - w) / ref
                    for fn in FINGER_NAMES])

    pc   = np.mean([pts[0], pts[5], pts[9], pts[13], pts[17]], axis=0)
    ref2 = np.linalg.norm(pts[9] - pts[0])
    ref2 = ref2 if ref2 > 1e-8 else 1.0
    pd   = np.array([np.linalg.norm(pts[FINGER_LANDMARKS[fn][3]] - pc) / ref2
                     for fn in FINGER_NAMES])

    op   = np.array([angle(pts[4], w, pts[20]) / 180.0])
    tips = [pts[FINGER_LANDMARKS[fn][3]] for fn in FINGER_NAMES]
    ifd  = np.array([np.linalg.norm(tips[i] - tips[i+1]) / ref for i in range(4)])
    nc   = ((pts - w) / ref).flatten()

    return np.concatenate([ca, cr, fd, pd, op, ifd, nc])  # 88


def two_hand_frame_features(hands_data):
    right = np.zeros(88)
    left  = np.zeros(88)
    for h in hands_data:
        feat = one_hand_features(h['landmarks'])
        if h['handedness'] == 'Right':
            right = feat
        else:
            left = feat
    return np.concatenate([right, left])  # 176


def zc(signal):
    if len(signal) < 3:
        return 0
    d = np.diff(signal)
    return np.sum(np.abs(np.diff(np.sign(d))) > 0)


def temporal_features(frame_buffer):
    arr     = np.array(frame_buffer)
    mean_f  = arr.mean(axis=0)
    std_f   = arr.std(axis=0)
    range_f = arr.max(axis=0) - arr.min(axis=0)
    zc_vals = np.array([zc(arr[:, i]) / max(len(arr) - 2, 1) for i in range(5)])
    return np.concatenate([mean_f, std_f, range_f, zc_vals])  # 533


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500

    data       = request.json
    hands_data = data.get('hands_data', [])
    uid        = data.get('uid', 'default')

    if uid not in user_buffers:
        user_buffers[uid] = {
            'frame_buffer': deque(maxlen=FRAMES_TO_CAPTURE),
            'pred_queue':   deque(maxlen=SMOOTH_FRAMES),
        }

    buf       = user_buffers[uid]['frame_buffer']
    pred_q    = user_buffers[uid]['pred_queue']
    n_hands   = len(hands_data)

    # ── لا توجد أيدي → مسح الكل ───────────────────────────────
    if not hands_data:
        buf.clear()
        pred_q.clear()
        return jsonify({
            "status":        "no_hand",
            "prediction":    LABEL_NO_HAND,
            "confidence":    0.0,
            "hand_detected": False,
            "hands_count":   0,
            "buffer_fill":   0,
            "buffer_needed": MIN_FRAMES_TO_PREDICT,
            "top3":          []
        })

    # ── إضافة الإطار ─────────────────────────────────────────
    frame_feat = two_hand_frame_features(hands_data)
    buf.append(frame_feat)
    buf_fill = len(buf)

    # ── البفر لا يزال يمتلئ ───────────────────────────────────
    if buf_fill < MIN_FRAMES_TO_PREDICT:
        return jsonify({
            "status":        "filling",
            "prediction":    LABEL_DETECTING,
            "confidence":    0.0,
            "hand_detected": True,
            "hands_count":   n_hands,
            "buffer_fill":   buf_fill,
            "buffer_needed": MIN_FRAMES_TO_PREDICT,
            "top3":          []
        })

    # ── استخراج الميزات ───────────────────────────────────────
    feat = temporal_features(buf)
    if len(feat) != FEATURE_SIZE:
        return jsonify({
            "status":        "error",
            "prediction":    LABEL_DETECTING,
            "confidence":    0.0,
            "hand_detected": True,
            "hands_count":   n_hands,
            "buffer_fill":   buf_fill,
            "buffer_needed": MIN_FRAMES_TO_PREDICT,
            "top3":          []
        })

    # ── تشغيل النموذج ─────────────────────────────────────────
    feat_scaled = scaler.transform([feat])
    proba       = model.predict_proba(feat_scaled)[0]

    top3_idx = np.argsort(proba)[::-1][:3]
    top3     = [{"label": classes[i], "confidence": round(float(proba[i]), 3)}
                for i in top3_idx if proba[i] > 0.01]

    raw_idx    = int(top3_idx[0])
    confidence = float(proba[raw_idx])
    label      = classes[raw_idx]

    # ── فلتر حركة "الم" ────────────────────────────────────────
    is_motion_ok = True
    if label in MOTION_LABELS:
        zc_seg = feat[-5:]
        if float(np.mean(zc_seg)) <= MOTION_ZC_THRESH:
            is_motion_ok = False

    # ── تحديث قائمة التنبؤات (Smoothing) ──────────────────────
    if is_motion_ok and label != LABEL_NOTHING and confidence >= CONFIDENCE_THRESHOLD:
        pred_q.append(raw_idx)
    else:
        pred_q.append(-1)

    # ── تصويت أغلبية على آخر SMOOTH_FRAMES تنبؤات ─────────────
    if len(pred_q) < 3:
        # لم تتراكم بيانات كافية للتصويت بعد
        return jsonify({
            "status":        "uncertain",
            "prediction":    label if confidence >= CONFIDENCE_THRESHOLD else LABEL_DETECTING,
            "confidence":    confidence,
            "hand_detected": True,
            "hands_count":   n_hands,
            "buffer_fill":   buf_fill,
            "buffer_needed": MIN_FRAMES_TO_PREDICT,
            "top3":          top3
        })

    preds      = list(pred_q)
    vote_count = {}
    for p in preds:
        vote_count[p] = vote_count.get(p, 0) + 1

    best_idx   = max(vote_count, key=vote_count.get)
    best_votes = vote_count[best_idx]
    min_votes  = max(2, len(preds) // 3)   # يكفي ثلث الأصوات على الأقل

    if best_idx == -1 or best_votes < min_votes:
        return jsonify({
            "status":        "uncertain",
            "prediction":    label if confidence >= CONFIDENCE_THRESHOLD else LABEL_DETECTING,
            "confidence":    confidence,
            "hand_detected": True,
            "hands_count":   n_hands,
            "buffer_fill":   buf_fill,
            "buffer_needed": MIN_FRAMES_TO_PREDICT,
            "top3":          top3
        })

    # ── إشارة مكتشفة بثقة ────────────────────────────────────
    final_label = classes[best_idx]
    final_conf  = float(proba[best_idx])

    return jsonify({
        "status":        "detected",
        "prediction":    final_label,
        "confidence":    final_conf,
        "hand_detected": True,
        "hands_count":   n_hands,
        "buffer_fill":   buf_fill,
        "buffer_needed": MIN_FRAMES_TO_PREDICT,
        "top3":          top3
    })


@app.route('/get_classes', methods=['GET'])
def get_classes():
    return jsonify({"classes": [c for c in classes if c != LABEL_NOTHING]})


@app.route('/reset_session', methods=['POST'])
def reset_session():
    uid = request.json.get('uid', 'default')
    if uid in user_buffers:
        del user_buffers[uid]
    return jsonify({"status": "ok"})


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
