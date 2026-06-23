"""
predict.py
----------
Loads the trained model and predicts a student's final score from input features.

Usage:
    python src/predict.py --study_hours 5 --attendance 85 --sleep 7.5 \
        --past_failures 0 --part_time_job 0 --extracurricular 1 \
        --parental_support 4 --internet_access 1
"""

import argparse
import joblib
import pandas as pd

FEATURE_ORDER = [
    "study_hours_per_day",
    "attendance_percent",
    "sleep_hours",
    "past_failures",
    "part_time_job",
    "extracurricular_activities",
    "parental_support_level",
    "internet_access",
]


def predict(study_hours, attendance, sleep, past_failures,
            part_time_job, extracurricular, parental_support, internet_access):

    model = joblib.load("models/best_model.pkl")

    row = pd.DataFrame([{
        "study_hours_per_day": study_hours,
        "attendance_percent": attendance,
        "sleep_hours": sleep,
        "past_failures": past_failures,
        "part_time_job": part_time_job,
        "extracurricular_activities": extracurricular,
        "parental_support_level": parental_support,
        "internet_access": internet_access,
    }])[FEATURE_ORDER]

    # Linear/Ridge models need the scaler; tree models don't.
    model_name = type(model).__name__
    if model_name in ("LinearRegression", "Ridge"):
        scaler = joblib.load("models/scaler.pkl")
        row = scaler.transform(row)

    score = model.predict(row)[0]
    return round(float(score), 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict a student's final exam score.")
    parser.add_argument("--study_hours", type=float, required=True)
    parser.add_argument("--attendance", type=float, required=True)
    parser.add_argument("--sleep", type=float, required=True)
    parser.add_argument("--past_failures", type=int, default=0)
    parser.add_argument("--part_time_job", type=int, choices=[0, 1], default=0)
    parser.add_argument("--extracurricular", type=int, choices=[0, 1], default=0)
    parser.add_argument("--parental_support", type=int, choices=[1, 2, 3, 4, 5], default=3)
    parser.add_argument("--internet_access", type=int, choices=[0, 1], default=1)

    args = parser.parse_args()

    result = predict(
        args.study_hours, args.attendance, args.sleep, args.past_failures,
        args.part_time_job, args.extracurricular, args.parental_support,
        args.internet_access
    )

    print(f"\nPredicted final score: {result} / 100\n")
