"""
eda.py
------
Exploratory Data Analysis on the student performance dataset.
Produces summary stats and saves visualizations to visuals/
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

sns.set_style("whitegrid")
os.makedirs("visuals", exist_ok=True)

df = pd.read_csv("data/student_performance.csv")

print("=" * 50)
print("DATASET OVERVIEW")
print("=" * 50)
print(df.info())
print("\nSummary statistics:\n", df.describe())
print("\nMissing values:\n", df.isnull().sum())

# 1. Correlation heatmap
plt.figure(figsize=(10, 7))
corr = df.corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("visuals/correlation_heatmap.png", dpi=150)
plt.close()

# 2. Study hours vs final score
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="study_hours_per_day", y="final_score", alpha=0.6)
sns.regplot(data=df, x="study_hours_per_day", y="final_score", scatter=False, color="red")
plt.title("Study Hours vs Final Score")
plt.xlabel("Study Hours per Day")
plt.ylabel("Final Score")
plt.tight_layout()
plt.savefig("visuals/study_hours_vs_score.png", dpi=150)
plt.close()

# 3. Attendance vs final score
plt.figure(figsize=(8, 6))
sns.scatterplot(data=df, x="attendance_percent", y="final_score", alpha=0.6, color="green")
sns.regplot(data=df, x="attendance_percent", y="final_score", scatter=False, color="darkgreen")
plt.title("Attendance vs Final Score")
plt.xlabel("Attendance (%)")
plt.ylabel("Final Score")
plt.tight_layout()
plt.savefig("visuals/attendance_vs_score.png", dpi=150)
plt.close()

# 4. Distribution of final scores
plt.figure(figsize=(8, 6))
sns.histplot(df["final_score"], bins=30, kde=True, color="purple")
plt.title("Distribution of Final Scores")
plt.xlabel("Final Score")
plt.tight_layout()
plt.savefig("visuals/score_distribution.png", dpi=150)
plt.close()

# 5. Past failures impact (boxplot)
plt.figure(figsize=(8, 6))
sns.boxplot(data=df, x="past_failures", y="final_score", palette="Set2")
plt.title("Past Failures vs Final Score")
plt.xlabel("Number of Past Failures")
plt.ylabel("Final Score")
plt.tight_layout()
plt.savefig("visuals/failures_vs_score.png", dpi=150)
plt.close()

print("\nAll visualizations saved to visuals/")
