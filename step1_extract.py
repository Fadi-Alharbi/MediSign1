"""
الخطوة الأولى: استخراج نقاط اليد من مقاطع الفيديو
قم بتشغيل هذا الملف أولاً

الميزات المستخرجة:
- زوايا انحناء الأصابع (Finger Curl Angles)
- نسب إغلاق الأصابع (Curl Ratios)  
- المسافات المعيارية من الرسغ (Normalized Distances)
- المسافات من قاعدة الكف (Palm Distances)
- زاوية فتح اليد الإجمالية
- الإحداثيات المعيارية (Normalized Coordinates)
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import pickle

# إعداد MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# ======== الإعدادات - عدّلها حسب جهازك ========
DATASET_PATH = "dataset"      # مجلد البيانات
OUTPUT_FILE  = "models/landmarks.pkl"  # ملف الحفظ
CLASSES      = ["الم", "حمل", "لا شيء"]  # أسماء المجلدات + فئة الراحة
FRAMES_PER_VIDEO = 30          # زيادة لالتقاط الحركة المتكررة
# =================================================

# تعريف فهارس نقاط الأصابع في MediaPipe
# كل إصبع له 4 نقاط: MCP (قاعدة), PIP (مفصل أول), DIP (مفصل ثاني), TIP (طرف)
FINGER_LANDMARKS = {
    'thumb':  [1, 2, 3, 4],        # الإبهام
    'index':  [5, 6, 7, 8],        # السبابة
    'middle': [9, 10, 11, 12],     # الوسطى
    'ring':   [13, 14, 15, 16],    # البنصر
    'pinky':  [17, 18, 19, 20],    # الخنصر
}
FINGER_NAMES = list(FINGER_LANDMARKS.keys())
WRIST_IDX = 0


def get_landmark_array(landmarks):
    """تحويل نقاط MediaPipe إلى مصفوفة numpy (21, 3)"""
    pts = []
    for lm in landmarks:
        pts.append([lm.x, lm.y, lm.z])
    return np.array(pts) 


def calculate_angle(a, b, c):
    """حساب الزاوية (بالدرجات) عند النقطة b بين المتجهين ba و bc"""
    ba = a - b
    bc = c - b
    
    dot = np.dot(ba, bc)
    mag_ba = np.linalg.norm(ba)
    mag_bc = np.linalg.norm(bc)
    
    if mag_ba < 1e-8 or mag_bc < 1e-8:
        return 180.0  # إصبع مستقيم
    
    cos_angle = np.clip(dot / (mag_ba * mag_bc), -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))


def calculate_finger_curl_angles(pts):
    """
    حساب زاوية انحناء كل إصبع
    زاوية صغيرة = إصبع مثني، زاوية كبيرة (~180) = إصبع مبسوط
    """
    angles = []
    for finger_name in FINGER_NAMES:
        indices = FINGER_LANDMARKS[finger_name]
        # الزاوية عند PIP (المفصل الرئيسي)
        mcp = pts[indices[0]]
        pip = pts[indices[1]]
        tip = pts[indices[3]]
        angle = calculate_angle(mcp, pip, tip)
        angles.append(angle / 180.0)  # تطبيع إلى [0, 1]
    return np.array(angles)


def calculate_curl_ratios(pts):
    """
    نسبة إغلاق كل إصبع (0 = مفتوح كلياً، 1 = مغلق كلياً)
    تقاس بمقارنة المسافة الحالية لطرف الإصبع من الرسغ مع أقصى مسافة ممكنة
    """
    wrist = pts[WRIST_IDX]
    ratios = []
    
    for finger_name in FINGER_NAMES:
        indices = FINGER_LANDMARKS[finger_name]
        tip = pts[indices[3]]   # طرف الإصبع
        mcp = pts[indices[0]]   # قاعدة الإصبع
        
        # المسافة من طرف الإصبع إلى الرسغ
        tip_to_wrist = np.linalg.norm(tip - wrist)
        # المسافة من قاعدة الإصبع إلى الرسغ (المرجع)
        mcp_to_wrist = np.linalg.norm(mcp - wrist)
        
        if mcp_to_wrist < 1e-8:
            ratios.append(0.0)
            continue
        
        # النسبة: إذا كان طرف الإصبع قريب من الرسغ = مغلق
        # نطبع بالنسبة لطول الإصبع التقريبي
        finger_length = 0
        for i in range(len(indices) - 1):
            finger_length += np.linalg.norm(pts[indices[i+1]] - pts[indices[i]])
        
        max_dist = mcp_to_wrist + finger_length
        if max_dist < 1e-8:
            ratios.append(0.0)
            continue
        
        # 1 - (المسافة الحالية / أقصى مسافة) = نسبة الإغلاق
        curl = 1.0 - np.clip(tip_to_wrist / max_dist, 0.0, 1.0)
        ratios.append(curl)
    
    return np.array(ratios)


def calculate_finger_distances(pts):
    """
    المسافة المعيارية لكل طرف إصبع من الرسغ
    معيارية = مقسومة على المسافة المرجعية (الإصبع الأوسط)
    """
    wrist = pts[WRIST_IDX]
    
    # المسافة المرجعية: الرسغ → قاعدة الإصبع الأوسط
    ref_dist = np.linalg.norm(pts[9] - wrist)
    if ref_dist < 1e-8:
        ref_dist = 1.0
    
    distances = []
    for finger_name in FINGER_NAMES:
        indices = FINGER_LANDMARKS[finger_name]
        tip = pts[indices[3]]
        dist = np.linalg.norm(tip - wrist) / ref_dist
        distances.append(dist)
    
    return np.array(distances)


def calculate_palm_distances(pts):
    """
    المسافة من طرف كل إصبع إلى مركز الكف
    مركز الكف = متوسط نقاط (0, 5, 9, 13, 17)
    """
    palm_center = np.mean([pts[0], pts[5], pts[9], pts[13], pts[17]], axis=0)
    
    ref_dist = np.linalg.norm(pts[9] - pts[0])
    if ref_dist < 1e-8:
        ref_dist = 1.0
    
    distances = []
    for finger_name in FINGER_NAMES:
        indices = FINGER_LANDMARKS[finger_name]
        tip = pts[indices[3]]
        dist = np.linalg.norm(tip - palm_center) / ref_dist
        distances.append(dist)
    
    return np.array(distances)


def calculate_inter_finger_distances(pts):
    """
    المسافات بين رؤوس الأصابع المتجاورة (4 ميزات)
    (إبهام-سبابة، سبابة-وسطى، وسطى-بنصر، بنصر-خنصر)
    تساعد في تمييز شكل اليد بدقة أكبر
    """
    wrist = pts[WRIST_IDX]
    ref_dist = np.linalg.norm(pts[9] - wrist)
    if ref_dist < 1e-8: ref_dist = 1.0
    
    tips = [pts[FINGER_LANDMARKS[fn][3]] for fn in FINGER_NAMES]
    inter_dists = []
    for i in range(len(tips) - 1):
        d = np.linalg.norm(tips[i] - tips[i+1]) / ref_dist
        inter_dists.append(d)
    return np.array(inter_dists)


def calculate_hand_openness(pts):
    """
    زاوية فتح اليد الإجمالية = الزاوية بين الإبهام والخنصر عند الرسغ
    """
    wrist = pts[WRIST_IDX]
    thumb_tip = pts[4]
    pinky_tip = pts[20]
    
    angle = calculate_angle(thumb_tip, wrist, pinky_tip)
    return np.array([angle / 180.0])  # تطبيع


def normalize_coordinates(pts):
    """
    تطبيع الإحداثيات: طرح الرسغ وقسمة على المسافة المرجعية
    هذا يجعل الميزات مستقلة عن موقع اليد في الكاميرا
    """
    wrist = pts[WRIST_IDX]
    ref_dist = np.linalg.norm(pts[9] - wrist)
    if ref_dist < 1e-8:
        ref_dist = 1.0
    
    normalized = (pts - wrist) / ref_dist
    return normalized.flatten()


def extract_geometric_features(hand_landmarks):
    """
    استخراج كل الميزات الهندسية من إطار واحد
    
    Returns:
        numpy array بحجم 88 (5+5+5+5+1+4+63)
    """
    pts = get_landmark_array(hand_landmarks)
    
    features = np.concatenate([
        calculate_finger_curl_angles(pts),    # 5: زوايا الانحناء
        calculate_curl_ratios(pts),           # 5: نسب الإغلاق
        calculate_finger_distances(pts),      # 5: المسافات من الرسغ
        calculate_palm_distances(pts),        # 5: المسافات من الكف
        calculate_hand_openness(pts),         # 1: فتح اليد
        calculate_inter_finger_distances(pts),# 4: المسافات بين رؤوس الأصابع [NEW]
        normalize_coordinates(pts),           # 63: الإحداثيات المعيارية
    ])
    
    return features


def calculate_zero_crossings(signal):
    """
    حساب عدد مرات تغير الاتجاه في إشارة
    (عدد مرات الفتح/الإغلاق المتكرر)
    """
    if len(signal) < 3:
        return 0
    
    # حساب الفروقات (الاشتقاق)
    diff = np.diff(signal)
    
    # عدد مرات تغير الاتجاه
    sign_changes = np.sum(np.abs(np.diff(np.sign(diff))) > 0)
    
    return sign_changes


def extract_landmarks_from_video(video_path, num_frames=FRAMES_PER_VIDEO):
    """استخراج الميزات الهندسية من فيديو واحد"""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames == 0:
        cap.release()
        return None
    
    # اختيار إطارات موزعة على طول الفيديو
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    all_features = []
    
    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.3
    ) as hands:
        
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret:
                continue
            
            # تحويل اللون
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)
            
            if results.multi_hand_landmarks:
                # استخراج الميزات الهندسية من اليد الأولى
                hand_lm = results.multi_hand_landmarks[0]
                features = extract_geometric_features(hand_lm.landmark)
                all_features.append(features)
            else:
                # إذا لم تُكتشف يد، نضع أصفاراً
                all_features.append(np.zeros(88))
    
    cap.release()
    
    if len(all_features) == 0:
        return None
    
    features_array = np.array(all_features)  # (num_frames, 84)
    
    # === الميزات الإحصائية الزمنية ===
    
    # 1. المتوسط (84)
    mean_features = features_array.mean(axis=0)
    
    # 2. الانحراف المعياري (84) — يكشف مقدار الحركة
    std_features = features_array.std(axis=0)
    
    # 3. النطاق: الفرق بين الحد الأعلى والأدنى (84) — مدى الحركة
    range_features = features_array.max(axis=0) - features_array.min(axis=0)
    
    # 4. تكرار التغير (Zero-crossing) لزوايا الأصابع الخمسة (5)
    # هذا هو المفتاح لإشارة الألم!
    zero_crossings = []
    for i in range(5):  # أول 5 ميزات = زوايا الانحناء
        zc = calculate_zero_crossings(features_array[:, i])
        # تطبيع بعدد الإطارات
        zero_crossings.append(zc / max(len(features_array) - 2, 1))
    zero_crossings = np.array(zero_crossings)
    
    # تجميع كل الميزات في متجه واحد
    feature_vector = np.concatenate([
        mean_features,      # 88
        std_features,       # 88
        range_features,     # 88
        zero_crossings,     # 5
    ])  # المجموع: 269
    
    return feature_vector


def main():
    print("=" * 50)
    print("  استخراج الميزات الهندسية من مقاطع الفيديو")
    print("  (زوايا الأصابع + المسافات + الحركة الزمنية)")
    print("=" * 50)
    
    X = []  # بيانات التدريب
    y = []  # التصنيفات
    
    for label_idx, class_name in enumerate(CLASSES):
        if class_name == "لا شيء":
            print(f"\n✨ توليد فئة: [لا شيء] (بيانات اصطناعية للراحة)")
            # توليد 50 عينة اصطناعية لليد في وضع الراحة
            for _ in range(50):
                # عينة ليد مفتوحة تماماً أو قبضة مع نويز بسيط
                is_fist = np.random.random() > 0.5
                mock_all_features = []
                for _f in range(FRAMES_PER_VIDEO):
                    # ميزات هندسية عشوائية تحاكي يد ثابتة
                    geo = np.random.normal(0.5, 0.05, 88)
                    if is_fist: geo[:5] = 0.9 # أصابع مغلقة
                    else: geo[:5] = 0.1       # أصابع مفتوحة
                    mock_all_features.append(geo)
                
                arr = np.array(mock_all_features)
                mean_f = arr.mean(axis=0)
                std_f = arr.std(axis=0) * 0.1 # حركة شبه معدومة
                range_f = arr.max(axis=0) - arr.min(axis=0)
                zc = np.zeros(5) # لا تكرار حركة
                
                features = np.concatenate([mean_f, std_f, range_f, zc])
                X.append(features)
                y.append(label_idx)
            print(f"   ✔ تم توليد 50 عينة بنجاح")
            continue

        class_path = os.path.join(DATASET_PATH, class_name)
        
        if not os.path.exists(class_path):
            print(f"⚠️  المجلد غير موجود: {class_path}")
            continue
        
        videos = [f for f in os.listdir(class_path) 
                  if f.endswith(('.mp4', '.avi', '.mov', '.MOV', '.MP4'))]
        
        print(f"\n📁 فئة: [{class_name}] — {len(videos)} فيديو")
        
        success = 0
        for video_file in videos:
            video_path = os.path.join(class_path, video_file)
            print(f"   ⏳ معالجة: {video_file}", end=" ")
            
            features = extract_landmarks_from_video(video_path)
            
            if features is not None:
                X.append(features)
                y.append(label_idx)
                success += 1
                print("✅")
            else:
                print("❌ (لم تُكتشف يد)")
        
        print(f"   ✔ تم معالجة {success}/{len(videos)} فيديو بنجاح")
    
    if len(X) == 0:
        print("\n❌ لم يتم استخراج أي بيانات! تحقق من مسارات المجلدات والفيديوهات.")
        return
    
    X = np.array(X)
    y = np.array(y)
    
    print(f"\n📊 إجمالي البيانات: {X.shape[0]} عينة، شكل المتجه: {X.shape[1]}")
    print(f"   الميزات: 88 هندسية × 3 إحصائيات + 5 zero-crossing = {X.shape[1]}")
    
    # حفظ البيانات
    os.makedirs("models", exist_ok=True)
    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump({'X': X, 'y': y, 'classes': CLASSES}, f)
    
    print(f"\n✅ تم حفظ البيانات في: {OUTPUT_FILE}")
    print("\n▶ الخطوة التالية: شغّل  step2_train.py")


if __name__ == "__main__":
    main()
