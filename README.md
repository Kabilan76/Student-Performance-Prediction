# 📊 Student Performance Prediction

A complete end-to-end data science project that analyzes which factors affect
student academic performance and predicts final exam scores using machine
learning regression models.

## 🎯 Project Overview

This project explores how lifestyle and academic factors — study habits,
attendance, sleep, past failures, part-time jobs, and more — relate to a
student's final exam score, and builds a regression model to predict that
score from these inputs.

## 📁 Project Structure

```
student-performance-ml/
├── data/
│   └── student_performance.csv      # Dataset (1000 student records)
├── src/
│   ├── generate_data.py             # Generates the synthetic dataset
│   ├── eda.py                       # Exploratory data analysis + plots
│   ├── train_model.py               # Trains & compares ML models
│   └── predict.py                   # CLI tool to predict a new score
├── visuals/                          # Saved charts from EDA
├── models/                           # Saved trained model + metrics
├── requirements.txt
└── README.md
```

## 📈 Features in the Dataset

| Feature | Description |
|---|---|
| `study_hours_per_day` | Average hours studied per day |
| `attendance_percent` | Class attendance percentage |
| `sleep_hours` | Average hours of sleep per night |
| `past_failures` | Number of past course failures |
| `part_time_job` | Whether the student works a part-time job (0/1) |
| `extracurricular_activities` | Participates in extracurriculars (0/1) |
| `parental_support_level` | Parental support, scale 1 (low) to 5 (high) |
| `internet_access` | Has reliable internet access (0/1) |
| `final_score` | Target variable — final exam score (0–100) |

## 🔍 Key Findings (from EDA)

- **Study hours** show the strongest positive correlation with final score.
- **Past failures** have the strongest negative correlation.
- **Attendance** has a moderate positive effect.
- Sleep has a non-linear effect — too little *or* too much sleep correlates
  with slightly lower scores.

See `visuals/` for the full set of charts (correlation heatmap, scatter
plots, score distribution, boxplots).

## 🤖 Models Compared

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression | ~5.0 | ~6.2 | **~0.76** |
| Ridge Regression | ~5.0 | ~6.2 | ~0.76 |
| Decision Tree | ~6.2 | ~7.6 | ~0.63 |
| Random Forest | ~5.4 | ~6.6 | ~0.72 |
| Gradient Boosting | ~5.4 | ~6.6 | ~0.72 |

*(Exact numbers are saved in `models/metrics_report.json` after training —
Linear Regression performs best here because the underlying relationships
in the data are largely linear.)*

## 🚀 How to Run

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate the dataset**
   ```bash
   python src/generate_data.py
   ```

3. **Run exploratory data analysis**
   ```bash
   python src/eda.py
   ```

4. **Train and compare models**
   ```bash
   python src/train_model.py
   ```

5. **Predict a score for a new student**
   ```bash
   python src/predict.py --study_hours 5 --attendance 85 --sleep 7.5 \
       --past_failures 0 --part_time_job 0 --extracurricular 1 \
       --parental_support 4 --internet_access 1
   ```

## 🛠️ Tech Stack

- Python 3
- pandas, numpy — data handling
- scikit-learn — model training & evaluation
- matplotlib, seaborn — visualization

## 📌 Future Improvements

- Add hyperparameter tuning (GridSearchCV)
- Deploy as a Streamlit web app
- Use a real-world dataset (e.g. UCI Student Performance Dataset) for
  comparison
- Add classification mode (pass/fail prediction)

## 📄 License

This project is open source and available under the MIT License.
