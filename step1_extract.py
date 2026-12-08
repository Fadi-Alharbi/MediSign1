"""
الخطوة الأولى: استخراج نقاط اليدين من كل إطار في كل فيديو

- كل مجلد داخل dataset/ = كلمة (اسم المجلد هو الكلمة)
- يحفظ النقاط الخام لكل إطار في models/sequences.pkl
  (الميزات تُحسب لاحقاً في step2 بنفس كود التطبيق الحي: sign_core.py)
- يكتشف الفيديوهات المكررة الموجودة في أكثر من مجلد ويستبعدها
  لأنها تعلّم النموذج إجابتين متناقضتين لنفس الحركة.

التشغيل:  python step1_extract.py
"""

import hashlib
import os
import pickle
import sys

import cv2
import mediapipe as mp

DATASET_PATH = "dataset"
OUTPUT_FILE  = "models/sequences.pkl"
VIDEO_EXT    = ('.mp4', '.avi', '.mov', '.mkv', '.webm')

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def file_hash(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


ROTATE_FIX = {90: cv2.ROTATE_90_COUNTERCLOCKWISE,
              180: cv2.ROTATE_180,
              270: cv2.ROTATE_90_CLOCKWISE}


def open_video(path):
    """
    يفتح الفيديو ويرجع (cap, rotate_code).
    فيديوهات الجوال (واتساب) تحفظ الاتجاه كعلامة داخل الملف، وOpenCV 4.6
    يطبّقها بالاتجاه الخاطئ فتظهر الفيديوهات مقلوبة رأساً على عقب.
    لذلك نوقف التدوير التلقائي ونطبّق التدوير الصحيح بأنفسنا.
    """
    cap = cv2.VideoCapture(path)
    rot = int(cap.get(cv2.CAP_PROP_ORIENTATION_META) or 0) % 360
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 0)
    return cap, ROTATE_FIX.get(rot)


def extract_video(path, hands, face_det):
    """
    يرجع (frames, faces, width, height, fps)
      frames: لكل إطار قائمة أيدٍ
      faces:  لكل إطار [cx, cy, w] لمربع الوجه (معياري 0..1) أو None
    """
    cap, rot = open_video(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, faces, width, height = [], [], None, None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if rot is not None:
            frame = cv2.rotate(frame, rot)
        height, width = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        fd = face_det.process(rgb)
        face = None
        if fd.detections:
            best = max(fd.detections, key=lambda d: d.score[0])
            bb = best.location_data.relative_bounding_box
            face = [bb.xmin + bb.width / 2, bb.ymin + bb.height / 2, bb.width]
        faces.append(face)
        fr = []
        if res.multi_hand_landmarks and res.multi_handedness:
            for lm, hd in zip(res.multi_hand_landmarks, res.multi_handedness):
                fr.append({
                    "pts":   [[p.x, p.y, p.z] for p in lm.landmark],
                    "label": hd.classification[0].label,
                })
        frames.append(fr)
    cap.release()
    return frames, faces, width, height, fps


def main():
    print("=" * 60)
    print("  الخطوة 1: استخراج نقاط اليدين من الفيديوهات")
    print("=" * 60)

    classes = sorted(d for d in os.listdir(DATASET_PATH)
                     if os.path.isdir(os.path.join(DATASET_PATH, d)))
    if not classes:
        print("❌ لا توجد مجلدات داخل dataset/")
        return

    # ── كشف التكرار بين المجلدات ─────────────────────────────
    hash_to_classes = {}
    all_videos = []
    for c in classes:
        for f in sorted(os.listdir(os.path.join(DATASET_PATH, c))):
            if f.lower().endswith(VIDEO_EXT):
                p = os.path.join(DATASET_PATH, c, f)
                h = file_hash(p)
                hash_to_classes.setdefault(h, set()).add(c)
                all_videos.append((c, f, p, h))

    conflicts = {h for h, cs in hash_to_classes.items() if len(cs) > 1}
    if conflicts:
        print("\n⚠️  فيديوهات مكررة في أكثر من كلمة (سيتم استبعادها):")
        for c, f, p, h in all_videos:
            if h in conflicts:
                print(f"   - {c}/{f}")
        print("   ← احذف النسخة الخاطئة من المجلد الخطأ ثم أعد التشغيل.\n")

    samples = []
    seen = set()
    with mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2,
                                  model_complexity=1,
                                  min_detection_confidence=0.5,
                                  min_tracking_confidence=0.5) as hands,          mp.solutions.face_detection.FaceDetection(
             model_selection=1, min_detection_confidence=0.5) as face_det:
        for c in classes:
            vids = [v for v in all_videos if v[0] == c]
            print(f"\n📁 [{c}] — {len(vids)} فيديو")
            for _, f, p, h in vids:
                if h in conflicts:
                    print(f"   ⏭  {f[:45]} (مكرر — مستبعد)")
                    continue
                if h in seen:
                    print(f"   ⏭  {f[:45]} (نسخة مكررة داخل نفس الكلمة)")
                    continue
                seen.add(h)
                frames, faces, w, hgt, fps = extract_video(p, hands, face_det)
                with_hand = sum(1 for fr in frames if fr)
                status = "✅" if with_hand >= 4 else "⚠️ يد قليلة"
                with_face = sum(1 for fc in faces if fc)
                print(f"   {status} {f[:45]:45s} {len(frames):4d} إطار، يد في {with_hand}، وجه في {with_face}")
                if with_hand < 4:
                    continue
                samples.append({"label": c, "file": f, "frames": frames, "faces": faces,
                                "width": w, "height": hgt, "fps": fps})

    os.makedirs("models", exist_ok=True)
    with open(OUTPUT_FILE, "wb") as fh:
        pickle.dump({"classes": classes, "samples": samples}, fh)

    print("\n" + "=" * 60)
    for c in classes:
        n = sum(1 for s in samples if s["label"] == c)
        print(f"   [{c}]: {n} فيديو صالح")
    print(f"\n✅ تم الحفظ في: {OUTPUT_FILE}")
    print("▶ الخطوة التالية: python step2_train.py")


if __name__ == "__main__":
    main()
