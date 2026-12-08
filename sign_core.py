"""
sign_core.py — الكود المشترك بين التدريب (step1/step2) والتشغيل (app.py)

الفكرة: نفس الدالة تحوّل "مقطع إشارة" إلى متجه ميزات، سواء جاء المقطع
من فيديو التدريب أو من كاميرا المتصفح. هذا يمنع اختلاف الحسابات بين
التدريب والتشغيل (وهو سبب شائع لفشل النماذج على الكاميرا الحية).

تمثيل المقطع (segment):
    قائمة إطارات، كل إطار = قائمة أيدٍ، كل يد = dict:
        {"pts": [[x, y, z] * 21],   # إحداثيات MediaPipe المعيارية (0..1)
         "label": "Right" | "Left"}
    + width, height للصورة (لتصحيح نسبة العرض للارتفاع)
    + faces (اختياري): لكل إطار [cx, cy, w] لمربع الوجه (معياري 0..1) أو None
      موضع اليد بالنسبة للوجه مهم جداً في لغة الإشارة (عند الجبهة ≠ عند الصدر).
"""

import numpy as np

T_STEPS = 12          # عدد الخطوات الزمنية بعد إعادة التشكيل
TIPS    = [4, 8, 12, 16, 20]
MCPS    = [1, 5, 9, 13, 17]
PIPS    = [2, 6, 10, 14, 18]

MIN_SEGMENT_FRAMES = 4


# ─────────────────────────────────────────────────────────────
# 1) تحويل الإطارات الخام إلى مصفوفات (يد مسيطرة + يد ثانية)
# ─────────────────────────────────────────────────────────────
def _to_pixel(pts, width, height):
    """إحداثيات بنسبة أبعاد صحيحة (حتى لا يختلف فيديو طولي عن كاميرا عرضية)."""
    p = np.asarray(pts, dtype=np.float64).reshape(21, 3).copy()
    p[:, 0] *= width
    p[:, 1] *= height
    p[:, 2] *= width
    return p


def frames_to_arrays(frames, width, height, faces=None):
    """
    يرجع (hands, face):
        hands: مصفوفة (n, 2, 21, 3) — [اليد المسيطرة, اليد الثانية]، NaN عند الغياب
        face:  مصفوفة (n, 3) — [cx, cy, w] بالبكسل، NaN عند الغياب
    اليد المسيطرة = اليد الأكثر حضوراً وحركة في المقطع.
    إذا كانت المسيطرة "Left" نعكس المقطع أفقياً، فتصبح كل الإشارات
    وكأنها بيد يمنى — هذا يلغي مشكلة الكاميرا المعكوسة وأعسر/أيمن.
    """
    n = len(frames)
    by_label = {"Right": np.full((n, 21, 3), np.nan),
                "Left":  np.full((n, 21, 3), np.nan)}
    for i, fr in enumerate(frames):
        for h in fr:
            lab = h.get("label", "Right")
            lab = "Left" if lab == "Left" else "Right"
            if np.isnan(by_label[lab][i, 0, 0]):
                by_label[lab][i] = _to_pixel(h["pts"], width, height)
            else:
                # يدان بنفس التسمية (خطأ MediaPipe) → ضع الثانية في الخانة الأخرى
                other = "Left" if lab == "Right" else "Right"
                if np.isnan(by_label[other][i, 0, 0]):
                    by_label[other][i] = _to_pixel(h["pts"], width, height)

    def activity(arr):
        present = ~np.isnan(arr[:, 0, 0])
        if present.sum() == 0:
            return 0.0
        w = arr[present, 0, :2]
        palm = np.nanmedian(np.linalg.norm(arr[present, 9, :2] - arr[present, 0, :2], axis=1)) + 1e-6
        motion = np.sum(np.linalg.norm(np.diff(w, axis=0), axis=1)) / palm if len(w) > 1 else 0.0
        return present.sum() + 2.0 * motion

    dom_label = "Right" if activity(by_label["Right"]) >= activity(by_label["Left"]) else "Left"
    other_label = "Left" if dom_label == "Right" else "Right"
    hands = np.stack([by_label[dom_label], by_label[other_label]], axis=1)

    face = np.full((n, 3), np.nan)
    if faces is not None:
        for i, fc in enumerate(faces[:n]):
            if fc is not None:
                face[i] = [fc[0] * width, fc[1] * height, fc[2] * width]

    if dom_label == "Left":
        hands[..., 0] = width - hands[..., 0]   # انعكاس أفقي
        hands[..., 2] = -hands[..., 2]
        face[:, 0] = width - face[:, 0]
    return hands, face


# ─────────────────────────────────────────────────────────────
# 2) قص المقطع على فترة وجود اليد + سد الفجوات القصيرة
# ─────────────────────────────────────────────────────────────
def _fill_face(face):
    """الوجه شبه ثابت: نملأ الإطارات الناقصة بأقرب قيمة معروفة."""
    ok = ~np.isnan(face[:, 0])
    if ok.sum() == 0:
        return face
    t = np.arange(len(face))
    for j in range(3):
        face[:, j] = np.interp(t, t[ok], face[ok, j])
    return face


def trim_and_fill(hands, face=None):
    present_any = ~np.isnan(hands[:, 0, 0, 0]) | ~np.isnan(hands[:, 1, 0, 0])
    idx = np.where(present_any)[0]
    if len(idx) == 0:
        return None, None
    if face is not None:
        face = _fill_face(face.copy())[idx[0]: idx[-1] + 1]
    hands = hands[idx[0]: idx[-1] + 1].copy()
    n = len(hands)
    for h in range(2):
        present = ~np.isnan(hands[:, h, 0, 0])
        if present.sum() == 0 or present.all():
            continue
        t = np.arange(n)
        src = np.where(present)[0]
        # استيفاء خطي للفجوات الداخلية فقط
        flat = hands[:, h].reshape(n, -1)
        for j in range(flat.shape[1]):
            col = flat[:, j]
            inside = (t > src[0]) & (t < src[-1]) & ~present
            col[inside] = np.interp(t[inside], src, col[src])
        hands[:, h] = flat.reshape(n, 21, 3)
    return hands, face


# ─────────────────────────────────────────────────────────────
# 3) ميزات الإطار الواحد
# ─────────────────────────────────────────────────────────────
def _angle(a, b, c):
    ba, bc = a - b, c - b
    na, nc = np.linalg.norm(ba), np.linalg.norm(bc)
    if na < 1e-8 or nc < 1e-8:
        return 1.0
    return np.arccos(np.clip(np.dot(ba, bc) / (na * nc), -1, 1)) / np.pi


def hand_shape(p, palm):
    """شكل اليد: انثناء الأصابع + أطراف الأصابع بالنسبة للمعصم + اتجاه الكف."""
    w = p[0]
    curls = [_angle(p[m], p[pp], p[t]) for m, pp, t in zip(MCPS, PIPS, TIPS)]
    tips = ((p[TIPS] - w) / palm).flatten()                 # 15
    v1 = p[9] - w                                            # اتجاه الكف
    v2 = p[17] - p[5]
    normal = np.cross(v1, v2)
    nv1 = v1 / (np.linalg.norm(v1) + 1e-8)
    nn = normal / (np.linalg.norm(normal) + 1e-8)
    thumb_index = np.linalg.norm(p[4] - p[8]) / palm
    return np.concatenate([curls, tips, nv1, nn, [thumb_index]])   # 5+15+3+3+1 = 27


SHAPE_DIM = 27


# ─────────────────────────────────────────────────────────────
# 4) المقطع → متجه ميزات ثابت الطول
# ─────────────────────────────────────────────────────────────
def _resample(arr, steps):
    """إعادة تشكيل زمنية خطية إلى عدد ثابت من الخطوات (يتجاهل NaN)."""
    n = len(arr)
    if n == 1:
        return np.repeat(arr, steps, axis=0)
    src = np.linspace(0, 1, n)
    dst = np.linspace(0, 1, steps)
    out = np.empty((steps,) + arr.shape[1:])
    flat_in = arr.reshape(n, -1)
    flat_out = out.reshape(steps, -1)
    for j in range(flat_in.shape[1]):
        col = flat_in[:, j]
        ok = ~np.isnan(col)
        if ok.sum() == 0:
            flat_out[:, j] = np.nan
        elif ok.sum() == 1:
            flat_out[:, j] = col[ok][0]
        else:
            flat_out[:, j] = np.interp(dst, src[ok], col[ok])
    return out


FACE_DIM = 7


def _face_rel(face_row, dom_row, oth_row):
    """مواضع اليدين بالنسبة للوجه، مقسومة على عرض الوجه."""
    if face_row is None or np.isnan(face_row[0]) or face_row[2] < 1e-6:
        return np.zeros(FACE_DIM)
    c, fw = face_row[:2], face_row[2]
    out = np.zeros(FACE_DIM)
    if not np.isnan(dom_row[0, 0]):
        out[0:2] = (dom_row[0, :2] - c) / fw        # معصم اليد المسيطرة
        out[2:4] = (dom_row[8, :2] - c) / fw        # طرف السبابة
    if not np.isnan(oth_row[0, 0]):
        out[4:6] = (oth_row[0, :2] - c) / fw        # معصم اليد الثانية
    out[6] = 1.0
    return np.clip(out, -6, 6)


def segment_features(hands, face=None):
    """hands: (n, 2, 21, 3) بعد trim_and_fill → متجه ميزات أو None."""
    if hands is None or len(hands) < 2:
        return None
    dom = hands[:, 0]
    oth = hands[:, 1]
    dom_present = ~np.isnan(dom[:, 0, 0])
    if dom_present.sum() < 2:
        return None

    palm = np.nanmedian(np.linalg.norm(dom[dom_present, 9] - dom[dom_present, 0], axis=1))
    palm = palm if palm > 1e-6 else 1.0
    origin = np.nanmean(dom[dom_present, 0], axis=0)        # مركز حركة المعصم

    n = len(hands)
    per_frame = np.full((n, 2 * SHAPE_DIM + 3 + 3 + 1 + FACE_DIM), np.nan)
    for i in range(n):
        row = []
        if dom_present[i]:
            row.append(hand_shape(dom[i], palm))
            row.append((dom[i, 0] - origin) / palm)          # موضع المعصم (حركة)
        else:
            row.append(np.full(SHAPE_DIM, np.nan))
            row.append(np.full(3, np.nan))
        if not np.isnan(oth[i, 0, 0]):
            row.append(hand_shape(oth[i], palm))
            ref = dom[i, 0] if dom_present[i] else origin
            row.append((oth[i, 0] - ref) / palm)             # موضع اليد الثانية نسبةً للأولى
            row.append([1.0])
        else:
            row.append(np.zeros(SHAPE_DIM))
            row.append(np.zeros(3))
            row.append([0.0])
        row.append(_face_rel(face[i] if face is not None else None, dom[i], oth[i]))
        per_frame[i] = np.concatenate(row)

    seq = _resample(per_frame, T_STEPS)
    seq = np.nan_to_num(seq, nan=0.0)

    wrist = per_frame[:, SHAPE_DIM:SHAPE_DIM + 3]
    ok = ~np.isnan(wrist[:, 0])
    w = wrist[ok]
    path = np.sum(np.linalg.norm(np.diff(w[:, :2], axis=0), axis=1)) if len(w) > 1 else 0.0
    extent = (w[:, :2].max(axis=0) - w[:, :2].min(axis=0)) if len(w) else np.zeros(2)
    d1 = np.diff(w[:, 0]) if len(w) > 2 else np.zeros(1)
    d2 = np.diff(w[:, 1]) if len(w) > 2 else np.zeros(1)
    zc = [np.sum(np.diff(np.sign(d1[np.abs(d1) > 0.02])) != 0) if len(d1) > 1 else 0,
          np.sum(np.diff(np.sign(d2[np.abs(d2) > 0.02])) != 0) if len(d2) > 1 else 0]
    shape_std = np.nanstd(per_frame[:, :SHAPE_DIM], axis=0)
    global_f = np.concatenate([[path, *extent, *zc, np.mean(per_frame[:, -1])],
                               np.nan_to_num(shape_std)])
    # مواضع اليد نسبة للوجه أثناء وجود اليد المسيطرة (المتوسط والمدى)
    fr = per_frame[dom_present, -FACE_DIM:]
    global_f = np.concatenate([global_f, fr.mean(axis=0), fr.max(axis=0) - fr.min(axis=0)])

    return np.concatenate([seq.flatten(), global_f]).astype(np.float32)


def features_from_frames(frames, width, height, faces=None):
    hands, face = frames_to_arrays(frames, width, height, faces)
    hands, face = trim_and_fill(hands, face)
    if hands is None:
        return None
    present = (~np.isnan(hands[:, 0, 0, 0])).sum()
    if present < MIN_SEGMENT_FRAMES and len(hands) < MIN_SEGMENT_FRAMES:
        return None
    return segment_features(hands, face)


# ─────────────────────────────────────────────────────────────
# 5) Augmentation على مستوى الإحداثيات (قبل حساب الميزات)
# ─────────────────────────────────────────────────────────────
def augment_frames(frames, width, height, rng, faces=None):
    """
    نسخة معدّلة واقعياً من المقطع: قص زمني، سرعة، دوران، حجم، ضجيج، فقد إطارات.
    يرجع (frames, faces) — الوجه يتحرك مع نفس التحويل الهندسي.
    """
    n = len(frames)
    if faces is None:
        faces = [None] * n
    if n >= 6:
        a = rng.integers(0, max(1, int(n * 0.12)) + 1)
        b = n - rng.integers(0, max(1, int(n * 0.12)) + 1)
        frames = frames[a:max(b, a + 3)]
        faces = faces[a:max(b, a + 3)]
        n = len(frames)
    # سرعة: إعادة اختيار الإطارات
    speed = rng.uniform(0.75, 1.3)
    m = max(3, int(round(n / speed)))
    pick = np.clip(np.round(np.linspace(0, n - 1, m)).astype(int), 0, n - 1)
    frames = [frames[i] for i in pick]
    faces = [faces[i] for i in pick]

    ang = np.radians(rng.uniform(-12, 12))
    scale = rng.uniform(0.85, 1.15)
    shift = rng.uniform(-0.08, 0.08, size=2)
    noise = rng.uniform(0.002, 0.006)
    drop_p = rng.uniform(0, 0.12)
    c, s = np.cos(ang), np.sin(ang)
    aspect = width / height
    mirror = rng.random() < 0.5

    def tf(x, y):
        x = (x - 0.5) * aspect
        y = y - 0.5
        x, y = c * x - s * y, s * x + c * y
        return (x * scale) / aspect + 0.5 + shift[0], y * scale + 0.5 + shift[1]

    out, out_faces = [], []
    face_jit = rng.normal(0, 0.01, 3)
    for fr, fc in zip(frames, faces):
        if fc is None:
            out_faces.append(None)
        else:
            fx, fy = tf(fc[0], fc[1])
            fwid = fc[2] * scale * (1 + face_jit[2])
            if mirror:
                fx = 1 - fx
            out_faces.append([fx + face_jit[0], fy + face_jit[1], fwid])
        new_fr = []
        for h in fr:
            if rng.random() < drop_p:
                continue
            p = np.asarray(h["pts"], dtype=np.float64).reshape(21, 3).copy()
            p[:, 0], p[:, 1] = tf(p[:, 0], p[:, 1])
            p[:, 2] *= scale
            p += rng.normal(0, noise, p.shape)
            label = h["label"]
            if mirror:
                p[:, 0] = 1 - p[:, 0]
                p[:, 2] = -p[:, 2]
                label = "Left" if label == "Right" else "Right"
            new_fr.append({"pts": p, "label": label})
        out.append(new_fr)
    return out, out_faces


# ─────────────────────────────────────────────────────────────
# 6) أمثلة "غير معروف": حركات عشوائية بأشكال يد حقيقية
# ─────────────────────────────────────────────────────────────
UNKNOWN_LABEL = "__غير_معروف__"


def synth_unknown(samples, rng):
    """
    يصنع مقطعاً ليس إشارة: شكل يد مأخوذ من فيديو حقيقي يتحول تدريجياً إلى شكل
    يد من فيديو آخر (كلمة مختلفة غالباً)، مع مسار حركة عشوائي ناعم.
    يعلّم النموذج أن يقول "غير معروف" لحركات مثل حك الرأس أو تعديل الملابس
    بدل أن يخمّن كلمة.
    يرجع (frames, faces, width, height).
    """
    def random_hand_frame():
        for _ in range(50):
            s = samples[rng.integers(len(samples))]
            fr = [f for f in s["frames"] if f]
            if fr:
                return s, fr[rng.integers(len(fr))]
        return None, None

    s1, f1 = random_hand_frame()
    s2, f2 = random_hand_frame()
    if f1 is None or f2 is None:
        return None
    n = int(rng.integers(15, 70))
    a = np.asarray(f1[0]["pts"], dtype=np.float64)
    b = np.asarray(f2[0]["pts"], dtype=np.float64)
    b = b - b[0] + a[0]                       # نفس موضع البداية
    two = len(f1) > 1 and rng.random() < 0.35
    a2 = np.asarray(f1[1]["pts"], dtype=np.float64) if two else None

    # مسار عشوائي ناعم (أو شبه ثابت أحياناً)
    amp = rng.choice([0.004, 0.012, 0.025])
    steps = rng.normal(0, amp, size=(n, 2))
    k = int(rng.integers(3, 9))
    steps = np.array([steps[max(0, i - k):i + 1].mean(axis=0) for i in range(n)])
    path = np.cumsum(steps, axis=0)

    frames, faces = [], []
    face = None
    fcs = [fc for fc in s1.get("faces") or [] if fc]
    if fcs:
        face = fcs[len(fcs) // 2]
    for i in range(n):
        t = i / max(1, n - 1)
        p = (1 - t) * a + t * b
        p[:, :2] += path[i]
        fr = [{"pts": p, "label": f1[0]["label"]}]
        if two:
            q = a2.copy()
            q[:, :2] += path[i] * rng.uniform(-1, 1)
            fr.append({"pts": q, "label": f1[1]["label"]})
        frames.append(fr)
        faces.append(face)
    return frames, faces, s1["width"], s1["height"]


# ─────────────────────────────────────────────────────────────
# 7) قاعدة القبول — مشتركة بين التدريب (للتقييم) والخادم (للتشغيل)
# ─────────────────────────────────────────────────────────────
ACCEPT_MIN_CONFIDENCE = 0.35     # أقل احتمال لقبول الكلمة (0.35: أفضل توازن بين الخطأ والرفض في التقييم)


def decide(proba, model_classes, classes, unknown_label=UNKNOWN_LABEL):
    """
    proba: احتمالات النموذج لكل فئة (بترتيب model_classes)
    يرجع (accepted, reason, top) حيث top أفضل 3 كلمات حقيقية (بدون "غير معروف").
    """
    ranked = sorted(((classes[c], float(p)) for c, p in zip(model_classes, proba)),
                    key=lambda t: -t[1])
    is_unknown = ranked[0][0] == unknown_label
    top = [{"label": l, "confidence": round(p, 3)} for l, p in ranked if l != unknown_label][:3]
    accepted = (not is_unknown) and bool(top) and top[0]["confidence"] >= ACCEPT_MIN_CONFIDENCE
    reason = "" if accepted else ("unfamiliar" if is_unknown else "low_confidence")
    return accepted, reason, top
