"""
Unit tests for the NoShow Predictor.
Run: pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from models.predictor import NoShowPredictor, PredictionResult

BASE_PATIENT = {
    'patient_id': 'TEST001',
    'age': 35,
    'gender': 'F',
    'distance_km': 5.0,
    'prev_noshow_count': 0,
    'appointment_type': 'General',
    'lead_days': 7,
    'hour_of_day': 10,
    'day_of_week': 2,
    'sms_reminder_sent': 1,
    'weather_score': 0.8,
    'chronic_condition': 0,
    'insurance_type': 'Public',
}

@pytest.fixture(scope='module')
def predictor():
    return NoShowPredictor()

def test_predictor_loads(predictor):
    assert predictor is not None
    assert predictor.model is not None

def test_prediction_returns_result(predictor):
    result = predictor.predict(BASE_PATIENT)
    assert isinstance(result, PredictionResult)

def test_probability_in_range(predictor):
    result = predictor.predict(BASE_PATIENT)
    assert 0.0 <= result.noshow_probability <= 1.0

def test_risk_level_valid(predictor):
    result = predictor.predict(BASE_PATIENT)
    assert result.risk_level in ['LOW', 'MEDIUM', 'HIGH', 'CRITICAL']

def test_confidence_interval_valid(predictor):
    result = predictor.predict(BASE_PATIENT)
    lo, hi = result.confidence_interval
    assert lo <= result.noshow_probability <= hi
    assert 0 <= lo and hi <= 1

def test_high_risk_patient(predictor):
    risky = BASE_PATIENT.copy()
    risky.update({
        'prev_noshow_count': 5,
        'distance_km': 40,
        'sms_reminder_sent': 0,
        'lead_days': 50,
        'appointment_type': 'Mental Health',
        'insurance_type': 'None',
    })
    result = predictor.predict(risky)
    assert result.noshow_probability > 0.4, "High-risk patient should have elevated probability"

def test_low_risk_patient(predictor):
    safe = BASE_PATIENT.copy()
    safe.update({
        'prev_noshow_count': 0,
        'distance_km': 1.0,
        'sms_reminder_sent': 1,
        'lead_days': 3,
        'weather_score': 1.0,
    })
    result = predictor.predict(safe)
    assert result.noshow_probability < 0.7, "Low-risk patient should have lower probability"

def test_risk_factors_not_empty(predictor):
    result = predictor.predict(BASE_PATIENT)
    assert len(result.top_risk_factors) >= 1

def test_recommendation_not_empty(predictor):
    result = predictor.predict(BASE_PATIENT)
    assert len(result.recommendation) > 10

def test_metrics_available(predictor):
    m = predictor.get_metrics()
    assert 'roc_auc' in m
    assert 'accuracy' in m
    assert m['roc_auc'] > 0.5, "Model AUC should be above random baseline"

def test_prediction_consistency(predictor):
    r1 = predictor.predict(BASE_PATIENT)
    r2 = predictor.predict(BASE_PATIENT)
    assert r1.noshow_probability == r2.noshow_probability, "Predictions must be deterministic"
