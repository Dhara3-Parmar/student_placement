# Student Placement and Salary Prediction

This project predicts whether a student will get placed or not, and if placed, what salary package (in LPA) they can expect based on their academic scores, skills, and experience.

It has two main parts:
1. A Jupyter Notebook for data analysis, preprocessing, model training, and evaluation.
2. A multi-page Streamlit dashboard for interactive predictions.

---

## Project Structure

```
placement_prediction/
├── dashboard/
│   ├── main.py
│   ├── utils.py
│   └── pages/
│       ├── 1_Placement_Prediction.py
│       ├── 2_Data_Analysis.py
│       ├── 3_Model_Performance.py
│       ├── 4_Salary_Prediction.py
│       └── 5_Bulk_Salary_Prediction.py
├── datasets/
│   ├── studentplacement.csv
│   └── processed/
├── models/
│   ├── encoders.pkl
│   ├── feature_columns.json
│   ├── scaler_cls.pkl
│   ├── placement_logistic_regression.pkl
│   ├── placement_decision_tree.pkl
│   ├── placement_random_forest.pkl
│   ├── classification_metrics.csv
│   ├── linear_regression.pkl
│   ├── decision_tree.pkl
│   ├── random_forest.pkl
│   └── model_metrics.csv
├── notebook/
│   └── student_placement_project.ipynb
└── README.md
```

---

## Dataset and Preprocessing

- The dataset `studentplacement.csv` contains 100,000 student records.
- Checked for missing values and duplicate rows, then cleaned using mean imputation and `drop_duplicates()`.
- Used `LabelEncoder` to convert text columns (`gender`, `branch`, `college_tier`, `volunteer_experience`, `placement_status`) into numbers and saved them in `encoders.pkl`.
- Selected 12 input features: `cgpa`, `branch`, `college_tier`, `internships_count`, `projects_count`, `certifications_count`, `coding_skill_score`, `aptitude_score`, `communication_skill_score`, `mock_interview_score`, `attendance_percentage`, and `backlogs`.

---

## Machine Learning Problems Covered

### 1. Classification Problem (Placement Prediction)
- **Target**: `placement_status` (Placed or Not Placed)
- **Note**: `salary_package_lpa` is not used as an input here to avoid data leakage.
- **Data Split & Scaling**: 80/20 train-test split with `stratify=y_cls`, and `StandardScaler` (`scaler_cls.pkl`) for Logistic Regression.
- **Models Used**:
  - Logistic Regression
  - Decision Tree Classifier
  - Random Forest Classifier (default model in the dashboard)
- **Evaluation Metrics**: Accuracy, Precision, Recall, F1 Score, Confusion Matrix, and ROC-AUC Curve.

### 2. Regression Problem (Salary Package Prediction)
- **Target**: `salary_package_lpa` (only for Placed students)
- **Data Split**: 80/20 train-test split on placed students data.
- **Models Used**:
  - Linear Regression
  - Decision Tree Regressor
  - Random Forest Regressor (default model in the dashboard)
- **Evaluation Metrics**: MAE, MSE, RMSE, R2 Score, Actual vs Predicted plot, and Residuals plot.

### 3. Additional Topics
- **Cross-Validation**: 5-fold `cross_val_score` to check model consistency across different splits.
- **Hyperparameter Tuning**: `GridSearchCV` to test combinations of `max_depth` and `min_samples_split`.

---

## Streamlit Dashboard

The dashboard has separate pages for each task:
- `1_Placement_Prediction.py`: Predicts Placed / Not Placed and placement probability using classification models.
- `2_Data_Analysis.py`: Shows dataset charts and distributions.
- `3_Model_Performance.py`: Displays model comparison metrics.
- `4_Salary_Prediction.py`: Predicts expected salary package in LPA using regression models.
- `5_Bulk_Salary_Prediction.py`: Supports batch predictions from uploaded CSV files.

---

## How to Run

1. Open and run all cells in `notebook/student_placement_project.ipynb` to generate the dataset splits and `.pkl` model files.
2. Start the Streamlit app from the terminal:

```bash
cd placement_prediction/dashboard
streamlit run main.py
```
