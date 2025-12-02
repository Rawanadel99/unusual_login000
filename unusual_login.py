#!/usr/bin/env python
# coding: utf-8
"""
unusual_login.py
نسخة جاهزة للعمل على ملف login_data_large.csv في نفس الفولدر.
تقوم باستخراج ميزات زمنية، تدريب IsolationForest، وحفظ الأحداث والإنذارات والموديل.
"""

import os
import pandas as pd
import numpy as np
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

# -------------------- إعدادات المسارات (لو كل شيء في نفس الفولدر) -----
path_to_real_csv = r".\login_data_large.csv"
output_events = r".\events_with_time_features.csv"
output_alerts = r".\time_alerts_real.csv"
model_out = r".\isolation_forest_time.joblib"
contamination = 0.02   # قللي لو عايزة إنذار أقل، زي 0.01
# --------------------------------------------------------------------

def ensure_columns_and_load(path_csv):
    """يتأكد من وجود الملف ويجهز الأعمدة الأساسية مثل timestamp و user."""
    if not os.path.exists(path_csv):
        
        raise FileNotFoundError(f"CSV file not found: {path_csv}")

    df = pd.read_csv(path_csv, low_memory=False)

    # محاولة تحديد عمود timestamp تلقائياً
    if 'timestamp' not in df.columns:
        for c in ['timestamp', 'time', 'datetime', 'login_time', 'date']:
            if c in df.columns:
                df['timestamp'] = pd.to_datetime(df[c], errors='coerce')
                break

    # محاولة تحديد عمود المستخدم user_id أو user
    if 'user' not in df.columns and 'user_id' in df.columns:
        df['user'] = df['user_id'].astype(str)
    if 'user' not in df.columns:
        for c in ['username', 'account', 'email', 'user_id']:
            if c in df.columns:
                df['user'] = df[c].astype(str)
                break

    # قيم افتراضية بسيطة لو مفقودة
    if 'timestamp' not in df.columns:
        df['timestamp'] = pd.to_datetime(datetime.utcnow())
    if 'user' not in df.columns:
        df['user'] = 'unknown'

    # تحويل timestamp لزمن صحيح (drop للصفوف اللي فشل تحويلها)
    df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
    df = df.dropna(subset=['timestamp']).reset_index(drop=True)

    return df

def extract_time_features(df):
    """يستخرج ميزات زمنية مفيدة للموديل."""
    df['hour'] = df['timestamp'].dt.hour
    df['minute'] = df['timestamp'].dt.minute
    df['dayofweek'] = df['timestamp'].dt.dayofweek  # 0 = Monday
    df['is_night'] = ((df['hour'] >= 0) & (df['hour'] <= 5)).astype(int)
    df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)

    # ميزات مستخدمية: متوسط ساعة الدخول و انحرافها للتمثيل الشخصي
    df['avg_login_hour_user'] = df.groupby('user')['hour'].transform('mean')
    df['std_login_hour_user'] = df.groupby('user')['hour'].transform('std').fillna(0)
    df['hour_diff_from_avg'] = (df['hour'] - df['avg_login_hour_user']).abs()

    # إمكانية إضافة flag إن الجهاز جديد أو تغيير الموقع لو الأعمدة متاحة
    if 'device_id' in df.columns:
        # علامة للجهاز الجديد: أول ظهور للجهاز نعتبره جديد (يمكن تحسينها لاحقًا)
        df['device_seen_count'] = df.groupby(['user','device_id'])['device_id'].transform('count')
        df['is_new_device'] = (df['device_seen_count'] <= 1).astype(int)
    else:
        df['is_new_device'] = 0

    if 'location' in df.columns and 'home_location' in df.columns:
        df['location_changed'] = (df['location'] != df['home_location']).astype(int)
    else:
        df['location_changed'] = 0

    return df

def run_unusual_time_pipeline():
    # تحقق من وجود الملف
    if not os.path.exists(path_to_real_csv):
        print("❌ الملف غير موجود:", path_to_real_csv)
        return None

    df = ensure_columns_and_load(path_to_real_csv)
    print("✅ Loaded data:", len(df), "rows")

    # استخراج الميزات الزمنية
    df = extract_time_features(df)

    # تأكد من وجود أعمدة features المطلوبة، لو مش موجودة بعدها ضيف قيم افتراضية
    feature_cols = [
        'hour', 'is_night', 'is_weekend',
        'avg_login_hour_user', 'std_login_hour_user', 'hour_diff_from_avg',
        'is_new_device', 'location_changed'
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    if len(feature_cols) < 2:
        raise RuntimeError("مش لاقي ميزتين كفاية لتشغيل الموديل. اتأكد من الداتا.")

    # تجهيز الماتريكس للموديل (scaling مهم)
    X_raw = df[feature_cols].fillna(0).astype(float)
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    # تشغيل IsolationForest
    model = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    preds = model.fit_predict(X)  # 1 = inlier, -1 = outlier
    df['is_anomaly'] = (preds == -1).astype(int)

    # anomaly score عشان نرتب الإنذارات (negate لأن decision_function يعطي أكبر=أكثر طبيعية)
    try:
        df['anomaly_score_raw'] = -model.decision_function(X)
    except Exception:
        df['anomaly_score_raw'] = np.nan

    # قاعدة بسيطة إضافية: دخول بين 00:00-05:00 يُعتبر مشبوه
    df['is_suspicious_time'] = df['is_night']

    # final_alert = قاعدة OR موديل OR تغيير موقع + وقت الليل
    df['final_alert'] = ((df['is_anomaly'] == 1) |
                         (df['is_suspicious_time'] == 1) |
                         ((df.get('location_changed', 0) == 1) & (df['hour'] <= 6))).astype(int)

    # حفظ النتائج
    try:
        df.to_csv(output_events, index=False, encoding='utf-8')
        alerts = df[df['final_alert'] == 1].copy()
        alerts.to_csv(output_alerts, index=False, encoding='utf-8')
        joblib.dump({'model': model, 'scaler': scaler, 'feature_cols': feature_cols}, model_out)
    except Exception as e:
        print("خطأ أثناء الحفظ:", e)
        return df, None, model, scaler

    print(f"💾 Saved events: {output_events}")
    print(f"🚨 Saved alerts: {output_alerts} ({len(alerts)} alerts)")
    print(f"🧠 Model saved to: {model_out}")

    # اطبع أول عينات من الإنذارات في التيرمنال لتفقدها سريعًا
    if len(alerts) > 0:
        print("\n--- أمثلة على أول 10 إنذارات ---")
        print(alerts[['user','timestamp','hour','location','is_new_device','location_changed','is_anomaly','anomaly_score_raw']].head(10).to_string(index=False))
    else:
        print("لا توجد إنذارات (final_alert == 1) في الداتا.")

    summary = {
        "total_rows": len(df),
        "total_alerts": len(alerts),
        "feature_cols": feature_cols,
        "saved_events_path": output_events,
        "saved_alerts_path": output_alerts,
        "model_path": model_out
    }
    print("\nSummary:", summary)
    return df, alerts, model, scaler

if __name__ == "__main__":
    run_unusual_time_pipeline()
