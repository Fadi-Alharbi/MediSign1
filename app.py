import numpy as np
import pickle
import os
import time
from collections import deque
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# ======== الإعدادات ========
MODEL_FILE  = "models/sign_model.pkl"
SCALER_FILE = "models/scaler.pkl"
CONFIDENCE_THRESHOLD = 0.90
SMOOTHING_FRAMES     = 15
FRAMES_TO_CAPTURE    = 30

LABEL_DETECTING = "جاري التعرف..."
LABEL_PAIN      = "الم"
LABEL_PREG      = "حمل"

FINGER_LANDMARKS = {
    'thumb':  [1, 2, 3, 4],
    'index':  [5, 6, 7, 8],
    'middle': [9, 10, 11, 12],
    'ring':   [13, 14, 15, 16],
    'pinky':  [17, 18, 19, 20],
}
FINGER_NAMES = list(FINGER_LANDMARKS.keys())
WRIST_IDX = 0

# --- State Management (In-memory buffer for the demo) ---
# In a real production app, use Redis or a session-based storage
user_buffers = {}

# Load Model once at startup
if os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE):
    with open(MODEL_FILE, 'rb') as f:
        model_data = pickle.load(f)
    with open(SCALER_FILE, 'rb') as f:
        scaler = pickle.load(f)
    model = model_data['model']
    classes = model_data['classes']
else:
    model = None
    scaler = None
    classes = []
    print("Warning: Model or Scaler file not found!")

# --- Core Logic Functions (Preserved from original code) ---

def calculate_angle(a, b, c):
    ba, bc = a - b, c - b
    mag_ba, mag_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if mag_ba < 1e-8 or mag_bc < 1e-8: return 180.0
    cos_angle = np.clip(np.dot(ba, bc) / (mag_ba * mag_bc), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))

def calculate_finger_curl_angles(pts):
    return np.array([calculate_angle(pts[FINGER_LANDMARKS[fn][0]], pts[FINGER_LANDMARKS[fn][1]], pts[FINGER_LANDMARKS[fn][3]]) / 180.0 for fn in FINGER_NAMES])

def calculate_curl_ratios(pts):
    wrist = pts[WRIST_IDX]
    ratios = []
    for fn in FINGER_NAMES:
        idx = FINGER_LANDMARKS[fn]
        tip, mcp = pts[idx[3]], pts[idx[0]]
        tip_to_wrist = np.linalg.norm(tip - wrist)
        mcp_to_wrist = np.linalg.norm(mcp - wrist)
        if mcp_to_wrist < 1e-8:
            ratios.append(0.0); continue
        finger_length = sum(np.linalg.norm(pts[idx[i+1]] - pts[idx[i]]) for i in range(len(idx) - 1))
        max_dist = mcp_to_wrist + finger_length
        if max_dist < 1e-8:
            ratios.append(0.0); continue
        ratios.append(1.0 - np.clip(tip_to_wrist / max_dist, 0, 1))
    return np.array(ratios)

def calculate_finger_distances(pts):
    wrist = pts[WRIST_IDX]
    ref = np.linalg.norm(pts[9] - wrist)
    if ref < 1e-8: ref = 1.0
    return np.array([np.linalg.norm(pts[FINGER_LANDMARKS[fn][3]] - wrist) / ref for fn in FINGER_NAMES])

def calculate_palm_distances(pts):
    palm_center = np.mean([pts[0], pts[5], pts[9], pts[13], pts[17]], axis=0)
    ref = np.linalg.norm(pts[9] - pts[0])
    if ref < 1e-8: ref = 1.0
    return np.array([np.linalg.norm(pts[FINGER_LANDMARKS[fn][3]] - palm_center) / ref for fn in FINGER_NAMES])

def calculate_hand_openness(pts):
    return np.array([calculate_angle(pts[4], pts[WRIST_IDX], pts[20]) / 180.0])

def normalize_coordinates(pts):
    wrist = pts[WRIST_IDX]
    ref = np.linalg.norm(pts[9] - wrist)
    if ref < 1e-8: ref = 1.0
    return ((pts - wrist) / ref).flatten()

def calculate_inter_finger_distances(pts):
    wrist = pts[WRIST_IDX]
    ref = np.linalg.norm(pts[9] - wrist)
    if ref < 1e-8: ref = 1.0
    tips = [pts[FINGER_LANDMARKS[fn][3]] for fn in FINGER_NAMES]
    return np.array([np.linalg.norm(tips[i] - tips[i+1]) / ref for i in range(len(tips) - 1)])

def extract_geometric_features_from_json(landmarks_json):
    # landmarks_json is a list of {'x':..., 'y':..., 'z':...}
    pts = np.array([[lm['x'], lm['y'], lm['z']] for lm in landmarks_json])
    return np.concatenate([
        calculate_finger_curl_angles(pts),
        calculate_curl_ratios(pts),
        calculate_finger_distances(pts),
        calculate_palm_distances(pts),
        calculate_hand_openness(pts),
        calculate_inter_finger_distances(pts),
        normalize_coordinates(pts),
    ])

def calculate_zero_crossings(signal):
    if len(signal) < 3: return 0
    diff = np.diff(signal)
    return np.sum(np.abs(np.diff(np.sign(diff))) > 0)

def extract_features_realtime(feature_buffer):
    if len(feature_buffer) == 0: return None
    arr = np.array(feature_buffer)
    mean_f = arr.mean(axis=0)
    std_f = arr.std(axis=0)
    range_f = arr.max(axis=0) - arr.min(axis=0)
    zero_crossings = [calculate_zero_crossings(arr[:, i]) / max(len(arr) - 2, 1) for i in range(5)]
    return np.concatenate([mean_f, std_f, range_f, np.array(zero_crossings)])

# --- Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 500
        
    data = request.json
    landmarks = data.get('landmarks')
    uid = data.get('uid', 'default') # User session ID
    
    if uid not in user_buffers:
        user_buffers[uid] = {
            'feature_buffer': deque(maxlen=FRAMES_TO_CAPTURE),
            'prediction_queue': deque(maxlen=SMOOTHING_FRAMES)
        }
    
    state = user_buffers[uid]
    
    if not landmarks:
        state['feature_buffer'].clear()
        state['prediction_queue'].clear()
        return jsonify({
            "prediction": "لا توجد يد في الكاميرا",
            "confidence": 0.0,
            "hand_detected": False
        })

    # 1. Extract geometric features
    geo_features = extract_geometric_features_from_json(landmarks)
    
    if len(geo_features) == 88:
        state['feature_buffer'].append(geo_features)
    
    # 2. Extract temporal features and predict
    prediction_label = LABEL_DETECTING
    confidence_val = 0.0
    
    if len(state['feature_buffer']) >= FRAMES_TO_CAPTURE // 2:
        features = extract_features_realtime(state['feature_buffer'])
        if features is not None:
            features_scaled = scaler.transform([features])
            proba = model.predict_proba(features_scaled)[0]
            pred_idx = np.argmax(proba)
            confidence = proba[pred_idx]
            
            if confidence >= CONFIDENCE_THRESHOLD:
                if classes[pred_idx] == LABEL_PAIN:
                    # Logic for "Pain" movement check
                    zc_values = features[264:269]
                    avg_zc = np.mean(zc_values)
                    if avg_zc > 0.12: 
                        state['prediction_queue'].append(pred_idx)
                    else:
                        state['prediction_queue'].append(-1)
                else:
                    state['prediction_queue'].append(pred_idx)
            else:
                state['prediction_queue'].append(-1)
            
            if state['prediction_queue']:
                preds = list(state['prediction_queue'])
                best_pred = max(set(preds), key=preds.count)
                if best_pred != -1:
                    label = classes[best_pred]
                    if label != "لا شيء":
                        prediction_label = label
                        confidence_val = float(confidence)
    
    return jsonify({
        "prediction": prediction_label,
        "confidence": confidence_val,
        "hand_detected": True
    })

if __name__ == '__main__':
    # On Hugging Face Spaces, it runs on port 7860 by default
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)
