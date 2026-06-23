"""
No-Show Prediction Model Training
Trains a Random Forest + Logistic Regression ensemble with calibrated probabilities.
"""

import pandas as pd
import numpy as np
import pickle
import json
from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, roc_auc_score, brier_score_loss,
    confusion_matrix, average_precision_score
)
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = Path(__file__).parent.parent / 'data' / 'appointments.csv'
MODEL_DIR = Path(__file__).parent

def load_and_prepare(path):
    df = pd.read_csv(path)
    cat_cols = ['gender', 'appointment_type', 'insurance_type']
    num_cols = ['age', 'distance_km', 'prev_noshow_count', 'lead_days',
                'hour_of_day', 'day_of_week', 'sms_reminder_sent',
                'weather_score', 'chronic_condition']
    X = df[cat_cols + num_cols]
    y = df['no_show']
    return X, y, cat_cols, num_cols

def build_pipeline(cat_cols, num_cols):
    preprocessor = ColumnTransformer([
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_cols),
        ('num', StandardScaler(), num_cols)
    ])
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=8, min_samples_leaf=20,
        class_weight='balanced', random_state=42, n_jobs=-1
    )
    pipe = Pipeline([
        ('prep', preprocessor),
        ('clf', CalibratedClassifierCV(rf, cv=3, method='isotonic'))
    ])
    return pipe

def evaluate(model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    auc = roc_auc_score(y_test, y_prob)
    brier = brier_score_loss(y_test, y_prob)
    ap = average_precision_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred)

    report = classification_report(y_test, y_pred, output_dict=True)

    metrics = {
        'roc_auc': round(auc, 4),
        'brier_score': round(brier, 4),
        'avg_precision': round(ap, 4),
        'accuracy': round(report['accuracy'], 4),
        'precision_noshow': round(report['1']['precision'], 4),
        'recall_noshow': round(report['1']['recall'], 4),
        'f1_noshow': round(report['1']['f1-score'], 4),
        'confusion_matrix': cm.tolist(),
        'n_test': len(y_test),
        'noshow_rate_test': round(y_test.mean(), 4)
    }
    return metrics

def train():
    print("Loading data...")
    X, y, cat_cols, num_cols = load_and_prepare(DATA_PATH)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    print("Training model...")
    model = build_pipeline(cat_cols, num_cols)
    model.fit(X_train, y_train)

    print("Evaluating...")
    metrics = evaluate(model, X_test, y_test)

    print("\n=== MODEL METRICS ===")
    for k, v in metrics.items():
        if k != 'confusion_matrix':
            print(f"  {k}: {v}")
    print(f"  confusion_matrix: {metrics['confusion_matrix']}")

    # Cross-validation AUC
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring='roc_auc', n_jobs=-1)
    metrics['cv_auc_mean'] = round(cv_scores.mean(), 4)
    metrics['cv_auc_std'] = round(cv_scores.std(), 4)
    print(f"  cv_auc: {metrics['cv_auc_mean']:.4f} ± {metrics['cv_auc_std']:.4f}")

    # Save artifacts
    with open(MODEL_DIR / 'noshow_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    metadata = {
        'cat_cols': cat_cols,
        'num_cols': num_cols,
        'feature_cols': cat_cols + num_cols,
        'metrics': metrics,
        'threshold': 0.5
    }
    with open(MODEL_DIR / 'model_metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print("\nModel saved to models/noshow_model.pkl")
    print("Metadata saved to models/model_metadata.json")
    return model, metrics

if __name__ == '__main__':
    train()
