import pandas as pd
import numpy as np
import random

np.random.seed(42)
random.seed(42)

n = 5000

age = np.random.randint(18, 85, n)
gender = np.random.choice(['M', 'F'], n)
distance_km = np.random.exponential(8, n).clip(0.5, 60)
prev_noshow_count = np.random.poisson(1.2, n).clip(0, 8)
appointment_type = np.random.choice(
    ['General', 'Specialist', 'Dental', 'Mental Health', 'Follow-up'], n,
    p=[0.35, 0.25, 0.15, 0.10, 0.15]
)
lead_days = np.random.randint(1, 60, n)
hour_of_day = np.random.choice(range(8, 18), n)
day_of_week = np.random.choice(range(5), n)
sms_reminder_sent = np.random.choice([0, 1], n, p=[0.3, 0.7])
weather_score = np.random.uniform(0, 1, n)
chronic_condition = np.random.choice([0, 1], n, p=[0.6, 0.4])
insurance_type = np.random.choice(['Private', 'Public', 'None'], n, p=[0.45, 0.45, 0.10])

type_bonus = np.where(np.array(appointment_type) == 'Mental Health', 0.3, 0)

log_odds = (
    -1.5
    + 0.015 * (age - 40)
    + 0.04 * distance_km
    + 0.4 * prev_noshow_count
    + type_bonus
    + 0.01 * lead_days
    - 0.3 * sms_reminder_sent
    + 0.2 * (day_of_week == 0)
    + 0.15 * (hour_of_day >= 16)
    - 0.2 * weather_score
    + 0.1 * (np.array(insurance_type) == 'None')
    + np.random.normal(0, 0.5, n)
)

prob_noshow = 1 / (1 + np.exp(-log_odds))
no_show = (np.random.uniform(0, 1, n) < prob_noshow).astype(int)

df = pd.DataFrame({
    'patient_id': [f'P{str(i).zfill(5)}' for i in range(n)],
    'age': age,
    'gender': gender,
    'distance_km': distance_km.round(1),
    'prev_noshow_count': prev_noshow_count,
    'appointment_type': appointment_type,
    'lead_days': lead_days,
    'hour_of_day': hour_of_day,
    'day_of_week': day_of_week,
    'sms_reminder_sent': sms_reminder_sent,
    'weather_score': weather_score.round(2),
    'chronic_condition': chronic_condition,
    'insurance_type': insurance_type,
    'no_show': no_show
})

df.to_csv('/home/claude/health_noshow_agent/data/appointments.csv', index=False)
print(f"Dataset: {n} rows, {no_show.mean():.1%} no-show rate")
print(df.head(3))
