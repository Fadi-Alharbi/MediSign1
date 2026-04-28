"""
الخطوة الثانية: تدريب النموذج
شغّل هذا الملف بعد step1_extract.py
"""

import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

INPUT_FILE  = "models/landmarks.pkl"
MODEL_FILE  = "models/sign_model.pkl"
SCALER_FILE = "models/scaler.pkl"

def main():
    print("=" * 50)
    print("       تدريب نموذج التعرف على الإشارات")
    print("=" * 50)
    
    if not os.path.exists(INPUT_FILE):
        print(f"❌ ملف البيانات غير موجود: {INPUT_FILE}")
        return
    
    with open(INPUT_FILE, 'rb') as f:
        data = pickle.load(f)
    
    X, y, classes = data['X'], data['y'], data['classes']
    
    print(f"\n📊 البيانات: {len(X)} عينة, {X.shape[1]} ميزة")
    for i, c in enumerate(classes):
        print(f"   [{c}]: {np.sum(y == i)} عينة")
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    if len(X) < 10:
        X_train, X_test, y_train, y_test = X_scaled, X_scaled, y, y
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled, y, test_size=0.2, random_state=42, stratify=y)
    
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=15, min_samples_split=3,
            random_state=42, class_weight='balanced'),
        "SVM": SVC(kernel='rbf', C=10, gamma='scale', probability=True,
            class_weight='balanced', random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1,
            subsample=0.8, random_state=42),
    }
    
    best_model, best_score, best_name = None, 0, ""
    
    for name, model in models.items():
        if len(X) >= 6:
            min_cc = min(np.sum(y == i) for i in range(len(classes)))
            ns = max(min(5, min_cc), 2)
            cv = StratifiedKFold(n_splits=ns, shuffle=True, random_state=42)
            scores = cross_val_score(model, X_scaled, y, cv=cv)
            ms = scores.mean()
            print(f"   {name}: {ms*100:.1f}% (±{scores.std()*100:.1f}%)")
        else:
            model.fit(X_train, y_train)
            ms = model.score(X_test, y_test)
            print(f"   {name}: {ms*100:.1f}%")
        
        if ms > best_score:
            best_score, best_model, best_name = ms, model, name
    
    print(f"\n✅ أفضل نموذج: {best_name} ({best_score*100:.1f}%)")
    best_model.fit(X_scaled, y)
    
    y_pred = best_model.predict(X_scaled)
    print("\n📋 تقرير التصنيف:")
    print(classification_report(y, y_pred, target_names=classes, zero_division=0))
    
    if hasattr(best_model, 'feature_importances_'):
        imp = best_model.feature_importances_
        groups = [('زوايا الانحناء', 0, 5), ('نسب الإغلاق', 5, 10),
                  ('مسافات الرسغ', 10, 15), ('مسافات الكف', 15, 20),
                  ('تكرار الحركة', min(252, len(imp)), min(257, len(imp)))]
        print("\n📊 أهمية الميزات الرئيسية:")
        for gn, s, e in groups:
            if e <= len(imp):
                v = imp[s:e].sum()
                print(f"   {gn:25s} {v*100:5.1f}%")
    
    os.makedirs("models", exist_ok=True)
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump({'model': best_model, 'classes': classes,
                     'model_name': best_name, 'feature_size': X.shape[1]}, f)
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)
    
    print(f"\n✅ تم حفظ النموذج في: {MODEL_FILE}")
    print(f"▶ الخطوة التالية: شغّل  step3_realtime.py")

if __name__ == "__main__":
    main()
