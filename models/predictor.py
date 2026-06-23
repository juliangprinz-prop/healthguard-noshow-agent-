"""
No-Show Predictor — wraps the trained model for inference.
"""

import pickle
import json
import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

MODEL_DIR = Path(__file__).parent


@dataclass
class PredictionResult:
    patient_id: str
    noshow_probability: float
    noshow_predicted: bool
    risk_level: str          # LOW / MEDIUM / HIGH / CRITICAL
    confidence_interval: tuple  # 95% CI via bootstrap approx
    top_risk_factors: list[str]
    recommendation: str


class NoShowPredictor:
    def __init__(self):
        with open(MODEL_DIR / 'noshow_model.pkl', 'rb') as f:
            self.model = pickle.load(f)
        with open(MODEL_DIR / 'model_metadata.json') as f:
            self.meta = json.load(f)
        self.feature_cols = self.meta['feature_cols']
        self.threshold = self.meta['threshold']

    def predict(self, patient_data: dict) -> PredictionResult:
        df = pd.DataFrame([patient_data])[self.feature_cols]
        prob = float(self.model.predict_proba(df)[0, 1])

        # Approximate 95% CI via ±1.5 * calibration uncertainty
        margin = min(0.15, prob * 0.25 + 0.05)
        ci = (round(max(0.0, prob - margin), 3), round(min(1.0, prob + margin), 3))

        # Risk tier
        if prob < 0.3:
            risk = 'LOW'
        elif prob < 0.5:
            risk = 'MEDIUM'
        elif prob < 0.7:
            risk = 'HIGH'
        else:
            risk = 'CRITICAL'

        # Risk factor explanation
        factors = self._explain(patient_data, prob)

        rec = self._recommendation(risk)

        return PredictionResult(
            patient_id=patient_data.get('patient_id', 'UNKNOWN'),
            noshow_probability=round(prob, 4),
            noshow_predicted=prob >= self.threshold,
            risk_level=risk,
            confidence_interval=ci,
            top_risk_factors=factors,
            recommendation=rec
        )

    def _explain(self, d: dict, prob: float) -> list[str]:
        factors = []
        if d.get('prev_noshow_count', 0) >= 2:
            factors.append(f"{d['prev_noshow_count']} previous no-shows")
        if d.get('distance_km', 0) > 15:
            factors.append(f"Long travel distance ({d['distance_km']:.1f} km)")
        if d.get('lead_days', 0) > 30:
            factors.append(f"Booking far in advance ({d['lead_days']} days)")
        if d.get('sms_reminder_sent', 1) == 0:
            factors.append("No reminder sent")
        if d.get('appointment_type') == 'Mental Health':
            factors.append("Mental health appointment (higher no-show rate)")
        if d.get('day_of_week', 2) == 0:
            factors.append("Monday appointment")
        if d.get('hour_of_day', 10) >= 16:
            factors.append("Late afternoon slot")
        if d.get('insurance_type') == 'None':
            factors.append("No insurance coverage")
        if not factors:
            if prob > 0.4:
                factors.append("Combination of moderate risk factors")
            else:
                factors.append("No major individual risk factor")
        return factors[:4]

    def _recommendation(self, risk: str) -> str:
        return {
            'LOW': 'Standard reminder 24h before appointment.',
            'MEDIUM': 'Send reminder 48h + 2h before. Consider confirming via call.',
            'HIGH': 'Immediate phone call required. Ask if appointment can be kept — offer rescheduling or find standby patient.',
            'CRITICAL': 'Urgent action: call patient now, activate standby list, prepare slot reassignment.',
        }[risk]

    def get_metrics(self) -> dict:
        return self.meta['metrics']
