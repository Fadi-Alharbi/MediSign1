"""
الخطوة الثانية: تدريب النموذج مع Calibration أفضل
شغّل بعد step1_extract.py
"""

import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

INPUT_FILE  = "models/landmarks.pkl"
MODEL_FILE  = "models/sign_model.pkl"
SCALER_FILE = "models/scaler.pkl"


def main():
    print("=" * 55)
    print("      تدريب نموذج التعرف على الإشارات (محسّن)")
    print("=" * 55)

    if not os.path.exists(INPUT_FILE):
        print(f"❌ ملف البيانات غير موجود: {INPUT_FILE}")
        return

    with open(INPUT_FILE, 'rb') as f:
        data = pickle.load(f)

    X, y, classes = data['X'], data['y'], data['classes']

    print(f"\n📊 البيانات: {len(X)} عينة, {X.shape[1]} ميزة")
    for i, c in enumerate(classes):
        n = np.sum(y == i)
        if n > 0:
            print(f"   [{c}]: {n} عينة")

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    min_class = min(np.sum(y == i) for i in range(len(classes)) if np.sum(y == i) > 0)
    if len(X) >= 20 and min_class >= 2:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X_scaled, y, test_size=0.15, random_state=42, stratify=y)
    else:
        X_tr, X_te, y_tr, y_te = X_scaled, X_scaled, y, y

    ns = max(min(5, min_class), 2)
    cv = StratifiedKFold(n_splits=ns, shuffle=True, random_state=42)

    # ── النماذج الأساسية ──────────────────────────────────────
    rf_base  = RandomForestClassifier(
        n_estimators=600, max_depth=None, min_samples_split=2,
        min_samples_leaf=1, max_features='sqrt',
        random_state=42, class_weight='balanced', n_jobs=-1)

    svm_base = SVC(
        kernel='rbf', C=15, gamma='scale',
        probability=False, class_weight='balanced', random_state=42)

    gb_base  = GradientBoostingClassifier(
        n_estimators=300, max_depth=6, learning_rate=0.08,
        subsample=0.85, random_state=42)

    # SVM مع Calibration أفضل (isotonic أدق من Platt عند البيانات الكافية)
    svm_cal = CalibratedClassifierCV(svm_base, method='isotonic', cv=ns)

    models = {
        "Random Forest":      rf_base,
        "SVM+Calibration":    svm_cal,
        "Gradient Boosting":  gb_base,
    }

    print("\n🔍 مقارنة النماذج (Cross-Validation):")
    best_model, best_score, best_name = None, 0, ""

    for name, model in models.items():
        scores = cross_val_score(model, X_scaled, y, cv=cv, n_jobs=-1)
        ms     = scores.mean()
        print(f"   {name:25s}: {ms*100:.1f}% (±{scores.std()*100:.1f}%)")
        if ms > best_score:
            best_score, best_model, best_name = ms, model, name

    # ── Ensemble ──────────────────────────────────────────────
    print("\n🤝 تجربة نموذج مجمّع (Ensemble)...")
    rf2  = RandomForestClassifier(n_estimators=600, max_depth=None,
                                   random_state=42, class_weight='balanced', n_jobs=-1)
    svm2 = CalibratedClassifierCV(
        SVC(kernel='rbf', C=15, gamma='scale', probability=False,
            class_weight='balanced', random_state=42),
        method='isotonic', cv=ns)
    gb2  = GradientBoostingClassifier(n_estimators=300, max_depth=6,
                                       learning_rate=0.08, subsample=0.85, random_state=42)

    ensemble = VotingClassifier(
        estimators=[('rf', rf2), ('svm', svm2), ('gb', gb2)],
        voting='soft', n_jobs=-1)

    ens_scores = cross_val_score(ensemble, X_scaled, y, cv=cv, n_jobs=-1)
    ens_mean   = ens_scores.mean()
    print(f"   {'Ensemble (Soft Voting)':25s}: {ens_mean*100:.1f}% (±{ens_scores.std()*100:.1f}%)")

    if ens_mean > best_score:
        best_score, best_model, best_name = ens_mean, ensemble, "Ensemble"

    print(f"\n✅ أفضل نموذج: {best_name} ({best_score*100:.1f}%)")

    # ── تدريب نهائي على كل البيانات ───────────────────────────
    print("\n⏳ تدريب نهائي على كامل البيانات...")
    best_model.fit(X_scaled, y)

    y_pred = best_model.predict(X_scaled)
    print("\n📋 تقرير التصنيف (على بيانات التدريب):")
    print(classification_report(y, y_pred, target_names=classes, zero_division=0))

    # ── حفظ ───────────────────────────────────────────────────
    os.makedirs("models", exist_ok=True)
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump({
            'model':        best_model,
            'classes':      classes,
            'model_name':   best_name,
            'feature_size': X.shape[1],
            'num_hands':    2,
        }, f)
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)

    print(f"\n✅ تم حفظ النموذج في:  {MODEL_FILE}")
    print(f"✅ تم حفظ Scaler في: {SCALER_FILE}")
    print(f"▶ الخطوة التالية:  python app.py")


if __name__ == "__main__":
    main()
