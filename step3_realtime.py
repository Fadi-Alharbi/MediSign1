"""
الخطوة الثالثة: التعرف الفوري عبر الكاميرا
شغّل هذا الملف بعد التدريب
"""

import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import time
from collections import deque

# ======== الإعدادات ========
MODEL_FILE  = "models/sign_model.pkl"
SCALER_FILE = "models/scaler.pkl"
CONFIDENCE_THRESHOLD = 0.90  # عتبة صارمة جداً لضمان الدقة
SMOOTHING_FRAMES     = 15   # زيادة التنعيم لضمان الاستقرار
FRAMES_TO_CAPTURE    = 30   # نافذة زمنية كافية لرصد التكرار
# ===========================

# الألوان (BGR)
COLOR_BG_DARK   = (15, 15, 25)
COLOR_TEAL      = (180, 210, 50)
COLOR_WHITE     = (255, 255, 255)
COLOR_GRAY      = (120, 120, 130)
COLOR_RED       = (60, 60, 220)
COLOR_GREEN     = (80, 200, 100)
COLOR_AMBER     = (40, 170, 255)

LABEL_DETECTING = "جاري التعرف..."
LABEL_PAIN      = "الم"
LABEL_PREG      = "حمل"
LABEL_NOHAND    = "لا توجد يد في الكاميرا"

# نقاط الأصابع
FINGER_LANDMARKS = {
    'thumb':  [1, 2, 3, 4],
    'index':  [5, 6, 7, 8],
    'middle': [9, 10, 11, 12],
    'ring':   [13, 14, 15, 16],
    'pinky':  [17, 18, 19, 20],
}
FINGER_NAMES = list(FINGER_LANDMARKS.keys())
WRIST_IDX = 0


def draw_rtl_text(img, text, pos, font_scale=1.0, color=(255,255,255), thickness=2):
    """رسم نص عربي صحيح"""
    try:
        from PIL import Image, ImageDraw, ImageFont
        import arabic_reshaper
        from bidi.algorithm import get_display

        reshaped_text = arabic_reshaper.reshape(text)
        display_text = get_display(reshaped_text)

        pil_img = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        draw = ImageDraw.Draw(pil_img)

        font_size = int(font_scale * 40)
        font = None
        for f_path in ["C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/tahoma.ttf"]:
            if os.path.exists(f_path):
                try:
                    font = ImageFont.truetype(f_path, font_size)
                    break
                except: continue
        if font is None:
            font = ImageFont.load_default()

        draw.text(pos, display_text, font=font, fill=(color[2], color[1], color[0]))
        return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    except ImportError:
        label_map = {"جاري التعرف...": "Detecting...", "ألم": "PAIN",
                     "حمل": "PREGNANCY", "لا توجد يد في الكاميرا": "No hand"}
        en_text = label_map.get(text, text)
        cv2.putText(img, en_text, pos, cv2.FONT_HERSHEY_SIMPLEX,
                    font_scale, color, thickness, cv2.LINE_AA)
        return img


def get_landmark_array(landmarks):
    pts = []
    for lm in landmarks:
        pts.append([lm.x, lm.y, lm.z])
    return np.array(pts)


def calculate_angle(a, b, c):
    ba, bc = a - b, c - b
    mag_ba, mag_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if mag_ba < 1e-8 or mag_bc < 1e-8:
        return 180.0
    cos_angle = np.clip(np.dot(ba, bc) / (mag_ba * mag_bc), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def calculate_finger_curl_angles(pts):
    angles = []
    for fn in FINGER_NAMES:
        idx = FINGER_LANDMARKS[fn]
        angle = calculate_angle(pts[idx[0]], pts[idx[1]], pts[idx[3]])
        angles.append(angle / 180.0)
    return np.array(angles)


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
        finger_length = sum(np.linalg.norm(pts[idx[i+1]] - pts[idx[i]])
                           for i in range(len(idx) - 1))
        max_dist = mcp_to_wrist + finger_length
        if max_dist < 1e-8:
            ratios.append(0.0); continue
        ratios.append(1.0 - np.clip(tip_to_wrist / max_dist, 0, 1))
    return np.array(ratios)


def calculate_finger_distances(pts):
    wrist = pts[WRIST_IDX]
    ref = np.linalg.norm(pts[9] - wrist)
    if ref < 1e-8: ref = 1.0
    return np.array([np.linalg.norm(pts[FINGER_LANDMARKS[fn][3]] - wrist) / ref
                     for fn in FINGER_NAMES])


def calculate_palm_distances(pts):
    palm_center = np.mean([pts[0], pts[5], pts[9], pts[13], pts[17]], axis=0)
    ref = np.linalg.norm(pts[9] - pts[0])
    if ref < 1e-8: ref = 1.0
    return np.array([np.linalg.norm(pts[FINGER_LANDMARKS[fn][3]] - palm_center) / ref
                     for fn in FINGER_NAMES])


def calculate_hand_openness(pts):
    angle = calculate_angle(pts[4], pts[WRIST_IDX], pts[20])
    return np.array([angle / 180.0])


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
    inter_dists = []
    for i in range(len(tips) - 1):
        inter_dists.append(np.linalg.norm(tips[i] - tips[i+1]) / ref)
    return np.array(inter_dists)


def extract_geometric_features(hand_landmarks):
    """استخراج 88 ميزة هندسية من إطار واحد"""
    pts = get_landmark_array(hand_landmarks)
    return np.concatenate([
        calculate_finger_curl_angles(pts),    # 5
        calculate_curl_ratios(pts),           # 5
        calculate_finger_distances(pts),      # 5
        calculate_palm_distances(pts),        # 5
        calculate_hand_openness(pts),         # 1
        calculate_inter_finger_distances(pts),# 4 [NEW]
        normalize_coordinates(pts),           # 63
    ])


def calculate_zero_crossings(signal):
    if len(signal) < 3: return 0
    diff = np.diff(signal)
    return np.sum(np.abs(np.diff(np.sign(diff))) > 0)


def extract_features_realtime(feature_buffer):
    """استخراج الميزات من بفر الإطارات المتراكمة"""
    if len(feature_buffer) == 0:
        return None
    arr = np.array(feature_buffer)
    mean_f = arr.mean(axis=0)
    std_f = arr.std(axis=0)
    range_f = arr.max(axis=0) - arr.min(axis=0)
    
    zero_crossings = []
    for i in range(5):
        zc = calculate_zero_crossings(arr[:, i])
        zero_crossings.append(zc / max(len(arr) - 2, 1))
    
    return np.concatenate([mean_f, std_f, range_f, np.array(zero_crossings)])


def draw_ui(frame, prediction_text, confidence, hand_detected, fps):
    h, w = frame.shape[:2]
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (20, 20, 35), -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
    
    cv2.putText(frame, "Sign Language Medical Translator",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_TEAL, 2)
    cv2.putText(frame, f"FPS: {fps:.0f}",
                (w - 100, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_GRAY, 1)
    
    panel_h = 140
    overlay2 = frame.copy()
    cv2.rectangle(overlay2, (0, h - panel_h), (w, h), (20, 20, 35), -1)
    cv2.addWeighted(overlay2, 0.9, frame, 0.1, 0, frame)
    cv2.line(frame, (0, h - panel_h), (w, h - panel_h), COLOR_TEAL, 2)
    
    if not hand_detected:
        color, display_text = COLOR_GRAY, LABEL_NOHAND
    elif prediction_text == LABEL_DETECTING or prediction_text == "لا شيء":
        color, display_text = COLOR_AMBER, LABEL_DETECTING
    elif prediction_text == LABEL_PAIN:
        color, display_text = COLOR_RED, "ألم"
    elif prediction_text == LABEL_PREG:
        color, display_text = COLOR_GREEN, "حمل"
    else:
        color, display_text = COLOR_WHITE, prediction_text
    
    font_size = 1.5 if len(display_text) < 20 else 1.2
    text_x = w // 2 - (len(display_text) * 12)
    frame = draw_rtl_text(frame, display_text, (text_x, h - panel_h + 35),
                          font_scale=font_size, color=color)
    
    if confidence > 0 and hand_detected and prediction_text != LABEL_DETECTING:
        bar_w = int((w - 40) * confidence)
        cv2.rectangle(frame, (20, h - 40), (w - 20, h - 15), (50, 50, 60), -1)
        cv2.rectangle(frame, (20, h - 40), (20 + bar_w, h - 15), color, -1)
        cv2.putText(frame, f"{confidence*100:.0f}%",
                    (w//2 - 20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLOR_WHITE, 2)
    
    indicator_color = COLOR_GREEN if hand_detected else COLOR_RED
    cv2.circle(frame, (w - 30, h - panel_h + 30), 10, indicator_color, -1)
    
    return frame


WINDOW_NAME = "Medical Sign Language Translator"


def main():
    print("=" * 50)
    print("   نظام ترجمة لغة الإشارة الطبية - فوري")
    print("=" * 50)
    
    if not os.path.exists(MODEL_FILE):
        print(f"❌ النموذج غير موجود: {MODEL_FILE}")
        return
    
    with open(MODEL_FILE, 'rb') as f:
        model_data = pickle.load(f)
    with open(SCALER_FILE, 'rb') as f:
        scaler = pickle.load(f)
    
    model   = model_data['model']
    classes = model_data['classes']
    
    print(f"✅ تم تحميل النموذج: {model_data['model_name']}")
    print(f"   الفئات: {classes}")
    print(f"\n🎥 فتح الكاميرا... (اضغط Q للخروج، أو أغلق النافذة بزر X)")
    
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    
    feature_buffer   = deque(maxlen=FRAMES_TO_CAPTURE)
    prediction_queue = deque(maxlen=SMOOTHING_FRAMES)
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    
    if not cap.isOpened():
        print("❌ تعذّر فتح الكاميرا!")
        return
    
    prev_time = time.time()
    current_prediction = LABEL_DETECTING
    current_confidence = 0.0
    
    try:
        with mp_hands.Hands(
            static_image_mode=False, max_num_hands=2,
            min_detection_confidence=0.5, min_tracking_confidence=0.5
        ) as hands:
            
            while True:
                ret, frame = cap.read()
                if not ret: break
                
                curr_time = time.time()
                fps = 1.0 / (curr_time - prev_time + 1e-9)
                prev_time = curr_time
                
                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = hands.process(rgb)
                
                hand_detected = results.multi_hand_landmarks is not None
                
                if hand_detected:
                    for hand_lm in results.multi_hand_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                            mp_drawing.DrawingSpec(color=COLOR_TEAL, thickness=2, circle_radius=3),
                            mp_drawing.DrawingSpec(color=(255,255,255), thickness=1))
                    
                    # استخراج الميزات الهندسية
                    hand_lm = results.multi_hand_landmarks[0]
                    geo_features = extract_geometric_features(hand_lm.landmark)
                    
                    if len(geo_features) == 88:
                        feature_buffer.append(geo_features)
                    
                    if len(feature_buffer) >= FRAMES_TO_CAPTURE // 2:
                        features = extract_features_realtime(feature_buffer)
                        if features is not None:
                            features_scaled = scaler.transform([features])
                            proba = model.predict_proba(features_scaled)[0]
                            pred_idx = np.argmax(proba)
                            confidence = proba[pred_idx]
                            
                            if confidence >= CONFIDENCE_THRESHOLD:
                                # فلتر إضافي لإشارة الألم: يجب وجود حركة تكرارية حقيقية
                                if classes[pred_idx] == LABEL_PAIN:
                                    # الميزات من الفهرس 264 إلى 268 هي الـ Zero-Crossings للأصابع
                                    zc_values = features[264:269]
                                    avg_zc = np.mean(zc_values)
                                    
                                    # إذا لم يكن هناك تكرار كافٍ (ثني وفتح)، نعتبرها "جاري التعرف"
                                    if avg_zc > 0.12: 
                                        prediction_queue.append(pred_idx)
                                    else:
                                        prediction_queue.append(-1)
                                else:
                                    prediction_queue.append(pred_idx)
                            else:
                                prediction_queue.append(-1)
                            
                            if prediction_queue:
                                preds = list(prediction_queue)
                                best_pred = max(set(preds), key=preds.count)
                                if best_pred == -1:
                                    current_prediction = LABEL_DETECTING
                                    current_confidence = 0.0
                                else:
                                    label = classes[best_pred]
                                    if label == "لا شيء":
                                        current_prediction = LABEL_DETECTING
                                        current_confidence = 0.0
                                    else:
                                        current_prediction = label
                                        current_confidence = confidence
                            else:
                                current_prediction = LABEL_DETECTING
                                current_confidence = 0.0
                        else:
                            prediction_queue.append(-1)
                            current_prediction = LABEL_DETECTING
                            current_confidence = 0.0
                else:
                    feature_buffer.clear()
                    prediction_queue.clear()
                    current_prediction = LABEL_DETECTING
                    current_confidence = 0.0
                
                frame = draw_ui(frame, current_prediction, current_confidence, hand_detected, fps)
                cv2.imshow(WINDOW_NAME, frame)
                
                # التحقق من إغلاق النافذة بزر X
                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q') or key == 27:
                    break
    
    except KeyboardInterrupt:
        print("\n⚠️ تم الإيقاف بواسطة المستخدم")
    
    finally:
        # تنظيف شامل - مهم لنظام Windows
        cap.release()
        cv2.destroyAllWindows()
        # على Windows، يجب استدعاء waitKey عدة مرات لإجبار النافذة على الإغلاق
        for _ in range(5):
            cv2.waitKey(1)
        print("\n👋 تم إغلاق النظام")


if __name__ == "__main__":
    main()

