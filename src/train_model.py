"""
train_model.py
---------------
Trains and compares multiple regression models to predict student final scores.
Saves the best model to models/best_model.pkl and a metrics report.
"""

import pandas as pd
import numpy as np
import joblib
import os
import json

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

os.makedirs("models", exist_ok=True)

df = pd.read_csv("data/student_performance.csv")

X = df.drop(columns=["final_score"])
y = df["final_score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=42),
    "Random Forest": RandomForestRegressor(n_estimators=200, max_depth=8, random_state=42),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=150, max_depth=3, random_state=42),
}

results = {}
trained_models = {}

print("=" * 60)
print(f"{'Model':<20}{'MAE':>10}{'RMSE':>10}{'R2':>10}")
print("=" * 60)

for name, model in models.items():
    if name in ["Linear Regression", "Ridge Regression"]:
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    results[name] = {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2": round(r2, 3)}
    trained_models[name] = model

    print(f"{name:<20}{mae:>10.3f}{rmse:>10.3f}{r2:>10.3f}")

# Pick best model by R2
best_name = max(results, key=lambda k: results[k]["R2"])
best_model = trained_models[best_name]

print("\n" + "=" * 60)
print(f"Best model: {best_name}  (R2 = {results[best_name]['R2']})")
print("=" * 60)

# Feature importance for the best tree-based model (if applicable)
if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=False)
    print("\nFeature importances:")
    print(importances)

# Save best model + scaler + results
joblib.dump(best_model, "models/best_model.pkl")
joblib.dump(scaler, "models/scaler.pkl")

with open("models/metrics_report.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved best model to models/best_model.pkl")
print("Saved metrics report to models/metrics_report.json")
