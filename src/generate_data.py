"""
generate_data.py
-----------------
Generates a realistic synthetic dataset of student academic performance.
Run this once to produce data/student_performance.csv

Features are correlated in realistic ways:
- More study hours -> higher scores (with diminishing returns + noise)
- Better attendance -> higher scores
- Sleep too little or too much -> slightly hurts scores
- Past failures -> hurts scores
- Extracurricular / part-time job -> small negative time-tradeoff effect
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N = 1000

study_hours = np.clip(np.random.normal(loc=4, scale=2.2, size=N), 0, 12)
attendance = np.clip(np.random.normal(loc=80, scale=12, size=N), 40, 100)
sleep_hours = np.clip(np.random.normal(loc=6.8, scale=1.3, size=N), 3, 10)
past_failures = np.random.choice([0, 1, 2, 3], size=N, p=[0.6, 0.25, 0.1, 0.05])
part_time_job = np.random.choice([0, 1], size=N, p=[0.65, 0.35])
extracurricular = np.random.choice([0, 1], size=N, p=[0.55, 0.45])
parental_support = np.random.choice([1, 2, 3, 4, 5], size=N)  # 1=low, 5=high
internet_access = np.random.choice([0, 1], size=N, p=[0.15, 0.85])

# Sleep penalty: ideal range ~7-9 hours
sleep_penalty = -np.abs(sleep_hours - 8) * 1.5

base_score = (
    50
    + study_hours * 4.2
    + (attendance - 70) * 0.35
    + sleep_penalty
    - past_failures * 6.5
    - part_time_job * 2.5
    + extracurricular * 1.2
    + parental_support * 1.8
    + internet_access * 3.0
)

noise = np.random.normal(0, 6, size=N)
final_score = np.clip(base_score + noise, 0, 100)

df = pd.DataFrame({
    "study_hours_per_day": np.round(study_hours, 2),
    "attendance_percent": np.round(attendance, 1),
    "sleep_hours": np.round(sleep_hours, 2),
    "past_failures": past_failures,
    "part_time_job": part_time_job,
    "extracurricular_activities": extracurricular,
    "parental_support_level": parental_support,
    "internet_access": internet_access,
    "final_score": np.round(final_score, 2),
})

os.makedirs("data", exist_ok=True)
df.to_csv("data/student_performance.csv", index=False)
print(f"Generated {len(df)} rows -> data/student_performance.csv")
print(df.describe())
