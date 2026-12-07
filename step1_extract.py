"""
الخطوة الأولى: استخراج نقاط اليد من مقاطع الفيديو
يدعم يدين في نفس الوقت + Data Augmentation محسّن لتعويض قلة البيانات

متجه الميزات:
  - يد يمنى:  88 ميزة (أو أصفار إذا غائبة)
  - يد يسرى:  88 ميزة (أو أصفار إذا غائبة)
  إجمالي الإطار: 176 ميزة

الميزات الزمنية (لكل فيديو):
  - Mean  (176) + Std (176) + Range (176) + ZeroCrossings (5)
  = 533 ميزة
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import pickle

mp_hands = mp.solutions.hands

DATASET_PATH     = "dataset"
OUTPUT_FILE      = "models/landmarks.pkl"
CLASSES = [
    "الم",
    "حمل",
    "السلام",
    "الله",
    "بركاته",
    "عليكم",
    "رحمة",
    "لا شيء",
]
FRAMES_PER_VIDEO = 40
MIN_REAL_SAMPLES = 5
AUGMENT_TO       = 60   # رفع كل فئة إلى 60 عينة على الأقل

FINGER_LANDMARKS = {
    'thumb':  [1, 2, 3, 4],
    'index':  [5, 6, 7, 8],
    'middle': [9, 10, 11, 12],
    'ring':   [13, 14, 15, 16],
    'pinky':  [17, 18, 19, 20],
}
FINGER_NAMES = list(FINGER_LANDMARKS.keys())
WRIST_IDX    = 0


def get_pts(landmarks):
    return np.array([[lm.x, lm.y, lm.z] for lm in landmarks])


def calculate_angle(a, b, c):
    ba, bc = a - b, c - b
    mag_ba, mag_bc = np.linalg.norm(ba), np.linalg.norm(bc)
    if mag_ba < 1e-8 or mag_bc < 1e-8:
        return 180.0
    return np.degrees(np.arccos(np.clip(np.dot(ba, bc) / (mag_ba * mag_bc), -1.0, 1.0)))


def curl_angles(pts):
    return np.array([
        calculate_angle(pts[FINGER_LANDMARKS[fn][0]],
                        pts[FINGER_LANDMARKS[fn][1]],
                        pts[FINGER_LANDMARKS[fn][3]]) / 180.0
        for fn in FINGER_NAMES])


def curl_ratios(pts):
    wrist = pts[WRIST_IDX]
    r = []
    for fn in FINGER_NAMES:
        idx = FINGER_LANDMARKS[fn]
        tip, mcp = pts[idx[3]], pts[idx[0]]
        tw = np.linalg.norm(tip - wrist)
        mw = np.linalg.norm(mcp - wrist)
        if mw < 1e-8:
            r.append(0.0)
            continue
        fl = sum(np.linalg.norm(pts[idx[i+1]] - pts[idx[i]]) for i in range(3))
        md = mw + fl
        r.append(1.0 - np.clip(tw / (md if md > 1e-8 else 1.0), 0, 1))
    return np.array(r)


def finger_distances(pts):
    wrist = pts[WRIST_IDX]
    ref   = np.linalg.norm(pts[9] - wrist)
    if ref < 1e-8:
        ref = 1.0
    return np.array([np.linalg.norm(pts[FINGER_LANDMARKS[fn][3]] - wrist) / ref
                     for fn in FINGER_NAMES])


def palm_distances(pts):
    pc  = np.mean([pts[0], pts[5], pts[9], pts[13], pts[17]], axis=0)
    ref = np.linalg.norm(pts[9] - pts[0])
    if ref < 1e-8:
        ref = 1.0
    return np.array([np.linalg.norm(pts[FINGER_LANDMARKS[fn][3]] - pc) / ref
                     for fn in FINGER_NAMES])


def hand_openness(pts):
    return np.array([calculate_angle(pts[4], pts[WRIST_IDX], pts[20]) / 180.0])


def inter_finger_dists(pts):
    wrist = pts[WRIST_IDX]
    ref   = np.linalg.norm(pts[9] - wrist)
    if ref < 1e-8:
        ref = 1.0
    tips = [pts[FINGER_LANDMARKS[fn][3]] for fn in FINGER_NAMES]
    return np.array([np.linalg.norm(tips[i] - tips[i+1]) / ref for i in range(4)])


def norm_coords(pts):
    wrist = pts[WRIST_IDX]
    ref   = np.linalg.norm(pts[9] - wrist)
    if ref < 1e-8:
        ref = 1.0
    return ((pts - wrist) / ref).flatten()


def extract_one_hand_features(landmarks):
    pts = get_pts(landmarks)
    return np.concatenate([
        curl_angles(pts),        # 5
        curl_ratios(pts),        # 5
        finger_distances(pts),   # 5
        palm_distances(pts),     # 5
        hand_openness(pts),      # 1
        inter_finger_dists(pts), # 4
        norm_coords(pts),        # 63
    ])  # = 88


def extract_two_hand_frame(hand_landmarks_list, handedness_list):
    right = np.zeros(88)
    left  = np.zeros(88)
    for lm, hand_info in zip(hand_landmarks_list, handedness_list):
        label = hand_info.classification[0].label
        feat  = extract_one_hand_features(lm.landmark)
        if label == 'Right':
            right = feat
        else:
            left = feat
    return np.concatenate([right, left])  # 176


def zero_crossings(signal):
    if len(signal) < 3:
        return 0
    diff = np.diff(signal)
    return int(np.sum(np.abs(np.diff(np.sign(diff))) > 0))


def video_to_feature_vector(video_path, num_frames=FRAMES_PER_VIDEO):
    cap   = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return None

    indices     = np.linspace(0, total - 1, num_frames, dtype=int)
    frames_feat = []

    with mp_hands.Hands(
        static_image_mode=True,
        max_num_hands=2,
        min_detection_confidence=0.3
    ) as hands:
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                frames_feat.append(np.zeros(176))
                continue
            rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)
            if results.multi_hand_landmarks and results.multi_handedness:
                feat = extract_two_hand_frame(
                    results.multi_hand_landmarks,
                    results.multi_handedness
                )
            else:
                feat = np.zeros(176)
            frames_feat.append(feat)

    cap.release()
    if not frames_feat:
        return None

    arr     = np.array(frames_feat)
    mean_f  = arr.mean(axis=0)
    std_f   = arr.std(axis=0)
    range_f = arr.max(axis=0) - arr.min(axis=0)
    zc      = np.array([zero_crossings(arr[:, i]) / max(len(arr) - 2, 1)
                        for i in range(5)])
    return np.concatenate([mean_f, std_f, range_f, zc])  # 533


# ===== Data Augmentation محسّن =====

def augment_noise_scale(sample, noise_std=0.012, scale_range=(0.92, 1.08)):
    """ضوضاء + تحجيم طفيف"""
    scale = np.random.uniform(*scale_range)
    noise = np.random.normal(0, noise_std, sample.shape)
    return sample * scale + noise


def augment_jitter_fingers(sample, jitter=0.02):
    """اهتزاز في الميزات الهندسية فقط (أول 25 ميزة لكل يد)"""
    out = sample.copy()
    # يمنى: الميزات 0-24، يسرى: 88-112 (بعد التحويل من 176 بداية المتجه)
    # في المتجه 533: المتوسط أولاً (176 ميزة)، ثم الانحراف، ثم المدى، ثم ZC
    # نضيف اهتزازاً على جزء المتوسط
    out[:25]    += np.random.normal(0, jitter, 25)
    out[88:113] += np.random.normal(0, jitter, 25)
    return out


def augment_temporal_stretch(sample, factor_range=(0.85, 1.15)):
    """تمدد/ضغط في الميزات الزمنية (std و range)"""
    out    = sample.copy()
    factor = np.random.uniform(*factor_range)
    out[176:352] *= factor   # std
    out[352:528] *= factor   # range
    return out


def augment_sample(sample):
    """تطبيق augmentation عشوائي متنوع"""
    funcs = [
        lambda s: augment_noise_scale(s, noise_std=0.010),
        lambda s: augment_noise_scale(s, noise_std=0.018, scale_range=(0.90, 1.10)),
        lambda s: augment_jitter_fingers(s, jitter=0.015),
        lambda s: augment_temporal_stretch(s),
        lambda s: augment_noise_scale(augment_jitter_fingers(s), noise_std=0.008),
    ]
    fn = np.random.choice(funcs)
    return fn(sample)


def augment_class_samples(X_class, target_count, label_idx):
    n      = len(X_class)
    needed = target_count - n
    if needed <= 0:
        return np.array([]), np.array([])
    X_aug, y_aug = [], []
    for i in range(needed):
        base = X_class[i % n]
        X_aug.append(augment_sample(base))
        y_aug.append(label_idx)
    return np.array(X_aug), np.array(y_aug)


def generate_nothing_class(count=100):
    X_nothing = []
    for _ in range(count):
        is_fist = np.random.random() > 0.5
        frames  = []
        for _ in range(FRAMES_PER_VIDEO):
            geo = np.random.normal(0.5, 0.05, 176)
            if is_fist:
                geo[:5]   = np.random.normal(0.88, 0.03, 5)
                geo[88:93] = np.random.normal(0.5, 0.05, 5)
            else:
                geo[:5]   = np.random.normal(0.12, 0.03, 5)
                geo[88:93] = np.random.normal(0.5, 0.05, 5)
            frames.append(geo)
        arr    = np.array(frames)
        mean_f = arr.mean(axis=0)
        std_f  = arr.std(axis=0) * 0.05
        range_f = arr.max(axis=0) - arr.min(axis=0)
        zc     = np.zeros(5)
        X_nothing.append(np.concatenate([mean_f, std_f, range_f, zc]))
    return np.array(X_nothing)


def main():
    print("=" * 60)
    print("  استخراج الميزات — يدان + Data Augmentation محسّن")
    print(f"  الفئات: {CLASSES}")
    print("=" * 60)

    X_all, y_all = [], []

    for label_idx, class_name in enumerate(CLASSES):

        if class_name == "لا شيء":
            print(f"\n✨ توليد [لا شيء] (اصطناعية) — 50 عينة")
            Xn = generate_nothing_class(50)
            X_all.extend(Xn)
            y_all.extend([label_idx] * len(Xn))
            continue

        class_path = os.path.join(DATASET_PATH, class_name)
        if not os.path.exists(class_path):
            print(f"\n⚠️  المجلد غير موجود: {class_path}")
            continue

        videos = [f for f in os.listdir(class_path)
                  if f.lower().endswith(('.mp4', '.avi', '.mov'))]

        print(f"\n📁 [{class_name}] — {len(videos)} فيديو")

        X_class = []
        for vf in videos:
            vpath = os.path.join(class_path, vf)
            print(f"   ⏳ {vf[:50]}", end=" → ")
            feat = video_to_feature_vector(vpath)
            if feat is not None:
                X_class.append(feat)
                print("✅")
            else:
                print("❌")

        if not X_class:
            print(f"   ⚠️  لا توجد عينات صالحة!")
            continue

        X_class = np.array(X_class)
        n_real  = len(X_class)
        print(f"   ✔ {n_real} عينة حقيقية")

        if n_real < AUGMENT_TO:
            X_aug, y_aug = augment_class_samples(X_class, AUGMENT_TO, label_idx)
            total = n_real + len(X_aug)
            print(f"   🔁 Augmentation: {n_real} → {total} عينة")
            X_all.extend(X_class)
            y_all.extend([label_idx] * n_real)
            if len(X_aug) > 0:
                X_all.extend(X_aug)
                y_all.extend(y_aug.tolist())
        else:
            X_all.extend(X_class)
            y_all.extend([label_idx] * n_real)

    if not X_all:
        print("\n❌ لا توجد بيانات!")
        return

    X = np.array(X_all)
    y = np.array(y_all)

    print(f"\n{'='*60}")
    print(f"📊 الإجمالي بعد Augmentation: {X.shape[0]} عينة، {X.shape[1]} ميزة")
    for i, c in enumerate(CLASSES):
        n = np.sum(y == i)
        if n > 0:
            bar = '█' * min(n, 50)
            print(f"   [{c:8s}]: {n:3d}  {bar}")

    os.makedirs("models", exist_ok=True)
    with open(OUTPUT_FILE, 'wb') as f:
        pickle.dump({'X': X, 'y': y, 'classes': CLASSES}, f)

    print(f"\n✅ تم الحفظ في: {OUTPUT_FILE}")
    print("▶ شغّل الآن: python step2_train.py")


if __name__ == "__main__":
    main()
