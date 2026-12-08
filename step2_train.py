"""
الخطوة الثانية: تدريب نموذج التعرف على الإشارات

- الميزات تُحسب بـ sign_core.py (نفس كود التطبيق الحي بالضبط)
- المصادر: الفيديوهات (models/sequences.pkl) + العينات المسجلة من الكاميرا (dataset_live/)
- Augmentation واقعي على الإحداثيات (دوران، حجم، سرعة، قص زمني، ضجيج)
- تقييم صادق "اترك مثالاً خارجاً": كل فيديو يُختبر بنموذج لم يرَه ولم يرَ
  أي نسخة معدّلة منه، فالدقة المعروضة تقارب الأداء على شخص جديد.
- فئة "غير معروف": حركات عشوائية بأشكال يد حقيقية، حتى يرد النموذج
  "غير واضحة" على الحركات التي ليست إشارات بدل أن يخمّن كلمة خاطئة.

التشغيل:  python step2_train.py
"""

import glob
import json
import os
import pickle
import sys

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sign_core import (UNKNOWN_LABEL, augment_frames, decide, features_from_frames,
                       synth_unknown)

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

INPUT_FILE = "models/sequences.pkl"
LIVE_DIR = "dataset_live"
MODEL_FILE = "models/sign_model.pkl"
AUG_MIN_PER_SAMPLE = 10     # أقل عدد نسخ معدّلة لكل مثال
AUG_TARGET_PER_CLASS = 160  # الفئات قليلة الأمثلة تحصل على نسخ أكثر
N_UNKNOWN = 80              # أمثلة "غير معروف" للتدريب
UNKNOWN_WEIGHT = float(os.environ.get("UNKNOWN_WEIGHT", 0.5))  # وزن فئة "غير معروف" مقارنة بكلمة
N_UNKNOWN_TEST = 60         # أمثلة منفصلة لقياس نسبة الرفض
SEED = 42

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass


def candidate_models():
    return {
        "RandomForest": lambda: RandomForestClassifier(
            n_estimators=400, n_jobs=-1, random_state=SEED),
        "ExtraTrees": lambda: ExtraTreesClassifier(
            n_estimators=400, max_features=0.3, n_jobs=-1, random_state=SEED),
        "Logistic": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)),
    }


def fit(model, X, y, w):
    if hasattr(model, "steps"):
        return model.fit(X, y, **{f"{model.steps[-1][0]}__sample_weight": w})
    return model.fit(X, y, sample_weight=w)


def load_samples():
    data = pickle.load(open(INPUT_FILE, "rb")) if os.path.exists(INPUT_FILE) \
        else {"classes": [], "samples": []}
    samples = [dict(s, source="video") for s in data["samples"]]
    for path in sorted(glob.glob(os.path.join(LIVE_DIR, "*", "*.json"))):
        try:
            s = json.load(open(path, encoding="utf-8"))
            s["label"] = os.path.basename(os.path.dirname(path))
            s["file"] = os.path.basename(path)
            s["source"] = "camera"
            samples.append(s)
        except Exception as e:
            print(f"   ⚠️ تعذّر قراءة {path}: {e}")
    classes = sorted({s["label"] for s in samples})
    return classes, samples


def build_features(samples, n_per_class, rng):
    """لكل مثال: الميزات الأصلية + نسخ معدّلة (كلها مشتقة من نفس المثال فقط)."""
    feats = []
    for s in samples:
        faces = s.get("faces")
        base = features_from_frames(s["frames"], s["width"], s["height"], faces)
        if base is None:
            feats.append(None)
            continue
        rows = [base]
        if s["source"] == "synthetic":
            feats.append(np.array(rows))
            continue
        k = max(AUG_MIN_PER_SAMPLE, AUG_TARGET_PER_CLASS // max(1, n_per_class[s["y"]]))
        for _ in range(k):
            fr, fc = augment_frames(s["frames"], s["width"], s["height"], rng, faces)
            f = features_from_frames(fr, s["width"], s["height"], fc)
            if f is not None:
                rows.append(f)
        feats.append(np.array(rows))
    return feats


def stack(feats, samples, idx, n_per_class, unk_idx=None):
    X = np.concatenate([feats[i] for i in idx])
    y = np.concatenate([[samples[i]["y"]] * len(feats[i]) for i in idx])
    g = np.concatenate([[i] * len(feats[i]) for i in idx])
    # كل كلمة لها نفس الوزن الإجمالي، وكل مثال داخلها نفس الوزن
    w = np.concatenate([np.full(len(feats[i]), 1.0 / (len(feats[i]) * n_per_class[samples[i]["y"]]))
                        for i in idx])
    if unk_idx is not None:
        w[y == unk_idx] *= UNKNOWN_WEIGHT
    return X, y, g, w / w.mean()


def main():
    print("=" * 60)
    print("  الخطوة 2: تدريب النموذج (تقييم صادق على أمثلة غير مرئية)")
    print("=" * 60)

    classes, samples = load_samples()
    if not samples:
        print("❌ لا توجد بيانات. شغّل أولاً: python step1_extract.py")
        return
    # أمثلة "ليست إشارة" المسجلة من الكاميرا تذهب لفئة غير معروف
    cam_unknown = [s for s in samples if s["label"] == UNKNOWN_LABEL]
    samples = [s for s in samples if s["label"] != UNKNOWN_LABEL]
    classes = [c for c in classes if c != UNKNOWN_LABEL]
    for s in samples:
        s["y"] = classes.index(s["label"])
    n_real = len(samples)

    # ── فئة "غير معروف" ──────────────────────────────────────
    rng_u = np.random.default_rng(SEED + 1)
    real = list(samples)
    classes = classes + [UNKNOWN_LABEL]
    unk_idx = len(classes) - 1
    for s in cam_unknown:
        s["y"] = unk_idx
        samples.append(s)
    if cam_unknown:
        print(f"   [ليست إشارة]: {len(cam_unknown)} من الكاميرا")
    for _ in range(N_UNKNOWN):
        u = synth_unknown(real, rng_u)
        if u:
            samples.append({"label": UNKNOWN_LABEL, "y": unk_idx, "frames": u[0], "faces": u[1],
                            "width": u[2], "height": u[3], "source": "synthetic"})
    labels = np.array([s["y"] for s in samples])
    n_per_class = np.bincount(labels, minlength=len(classes))

    print("\n📊 الأمثلة الحقيقية (فيديو + كاميرا):")
    for i, c in enumerate(classes[:-1]):
        cam = sum(1 for s in samples if s["y"] == i and s["source"] == "camera")
        extra = f"  (منها {cam} من الكاميرا)" if cam else ""
        print(f"   [{c}]: {n_per_class[i]}{extra}")

    rng = np.random.default_rng(SEED)
    print("\n⏳ حساب الميزات والنسخ المعدّلة...")
    feats = build_features(samples, n_per_class, rng)
    ok = [i for i, f in enumerate(feats) if f is not None]
    ok_real = [i for i in ok if i < n_real]
    ok_unk = [i for i in ok if i >= n_real]

    # ── تقييم صادق ────────────────────────────────────────────
    if len(ok_real) <= 150:
        splits = [([j for j in ok if j != i], [i]) for i in ok_real]     # اترك واحداً
        how = "اترك مثالاً واحداً خارجاً"
    else:
        sgk = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
        splits = [([ok_real[j] for j in tr] + ok_unk, [ok_real[j] for j in te])
                  for tr, te in sgk.split(np.zeros(len(ok_real)), labels[ok_real], ok_real)]
        how = "10 أجزاء"
    print(f"🔍 تقييم ({how}) — {len(splits)} تجربة...")

    # النتيجة لكل مثال مختبَر بنفس قاعدة قبول الخادم:
    # كلمة صحيحة / كلمة خاطئة / رفض ("أعد الإشارة")  — الرفض يُسجّل كـ unk_idx
    models = candidate_models()
    preds = {n: np.full(len(samples), -1) for n in models}
    for k, (tr, te) in enumerate(splits):
        X, y, _, w = stack(feats, samples, tr, n_per_class, unk_idx)
        for name, mk in models.items():
            m = fit(mk(), X, y, w)
            for i in te:
                pr = m.predict_proba(feats[i][:1])[0]
                accepted, _, top = decide(pr, m.classes_, classes)
                preds[name][i] = classes.index(top[0]["label"]) if accepted else unk_idx
        if (k + 1) % 10 == 0 or k + 1 == len(splits):
            print(f"   {k + 1}/{len(splits)}")

    print("\n📈 النتائج على أمثلة لم يرها النموذج (بنفس قاعدة القبول في التطبيق):")
    best, best_score, summary = None, -1e9, {}
    yt = labels[ok_real]
    words_present = [c for c in range(unk_idx) if np.any(yt == c)]
    for name in models:
        p = preds[name][ok_real]
        correct = np.mean(p == yt)
        wrong = np.mean((p != yt) & (p != unk_idx))
        rejected = np.mean(p == unk_idx)
        bal = np.mean([np.mean(p[yt == c] == c) for c in words_present])
        bal_wrong = np.mean([np.mean((p[yt == c] != c) & (p[yt == c] != unk_idx)) for c in words_present])
        # الكلمة الخاطئة أسوأ من الرفض (المريض يعيد الإشارة)، لذا نعاقبها
        score = bal - 0.5 * bal_wrong
        summary[name] = dict(correct=correct, wrong=wrong, rejected=rejected, bal=bal)
        print(f"   {name:12s}: صحيحة {correct * 100:5.1f}% | خاطئة {wrong * 100:5.1f}% | "
              f"رُفضت {rejected * 100:5.1f}% | متوسط الكلمات {bal * 100:5.1f}%")
        if score > best_score:
            best, best_score = name, score
    best_bal = summary[best]["bal"]
    print(f"\n✅ النموذج المختار: {best}")

    cm = confusion_matrix(labels[ok_real], preds[best][ok_real], labels=range(len(classes)))
    print("\n📋 لكل كلمة (صحيح / المجموع):")
    for i, c in enumerate(classes[:-1]):
        tot = cm[i].sum()
        if not tot:
            continue
        row = cm[i].copy(); row[i] = 0
        other = "رُفضت" if row.argmax() == unk_idx else classes[row.argmax()]
        conf = f"  ← تختلط مع [{other}] ×{row.max()}" if row.max() else ""
        warn = "  ⚠️ أضف أمثلة" if n_per_class[i] < 6 else ""
        print(f"   [{c:7s}] {cm[i, i]:2d}/{tot:<2d}{conf}{warn}")

    # ── التدريب النهائي على كل الأمثلة ────────────────────────
    print("\n⏳ تدريب نهائي على كل الأمثلة...")
    X, y, g, w = stack(feats, samples, ok, n_per_class, unk_idx)
    model = fit(models[best](), X, y, w)

    # ── قياس الرفض على حركات عشوائية جديدة لم يرها النموذج ─────
    rng_t = np.random.default_rng(SEED + 99)
    rejected, total = 0, 0
    for _ in range(N_UNKNOWN_TEST):
        u = synth_unknown(real, rng_t)
        f = features_from_frames(u[0], u[2], u[3], u[1]) if u else None
        if f is None:
            continue
        total += 1
        pr = model.predict_proba(f.reshape(1, -1))[0]
        accepted, _, _ = decide(pr, model.classes_, classes)
        rejected += not accepted
    reject_rate = rejected / max(1, total)
    print(f"🛡️ رفض الحركات العشوائية (ليست إشارات): {rejected}/{total} = {reject_rate * 100:.0f}%")

    os.makedirs("models", exist_ok=True)
    with open(MODEL_FILE, "wb") as f:
        pickle.dump({
            "model": model,
            "model_name": best,
            "classes": classes,
            "feature_dim": X.shape[1],
            "unknown_label": UNKNOWN_LABEL,
            "random_reject_rate": float(reject_rate),
            "cv_balanced_acc": float(best_bal),
            "cv_summary": {k: float(v) for k, v in summary[best].items()},
            "unknown_weight": UNKNOWN_WEIGHT,
            "videos_per_class": dict(zip(classes[:-1], n_per_class[:-1].tolist())),
        }, f)
    print(f"✅ تم حفظ النموذج: {MODEL_FILE}  ({len(X)} عينة تدريب، {X.shape[1]} ميزة)")
    print("▶ الخطوة التالية: python app.py")


if __name__ == "__main__":
    main()
