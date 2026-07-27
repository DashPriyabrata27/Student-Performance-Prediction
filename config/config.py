"""
===============================================================================
File Name   : config.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
Central configuration file for the entire project.

This module stores:

1. Project Settings
2. Visualization Settings
3. Dataset Paths
4. Directory Paths
5. Feature Lists
6. Target Variable
7. Train-Test Split Settings
8. Model Parameters
9. Model Paths
10. Model Reports
11. Hyperparameter Tuning Settings
12. Hyperparameter Reports
13. Model Evaluation
14. Error Analysis

===============================================================================
"""

from pathlib import Path

# =============================================================================
# 1. Project Settings
# =============================================================================

PROJECT_NAME = "Student Academic Risk Prediction"

RANDOM_STATE = 42

# =============================================================================
# 2. Visualization Settings
# =============================================================================

FIGURE_SIZE = (10, 6)

DPI = 150

# =============================================================================
# 3. Dataset Paths
# =============================================================================

RAW_DATA_PATH = Path(
    "data/01_raw/student_performance.csv"
)

CLEANED_DATA_PATH = Path(
    "data/02_cleaned/cleaned_data.csv"
)

FEATURE_ENGINEERED_DATA_PATH = Path(
    "data/03_feature_engineered/feature_engineered_data.csv"
)

PROCESSED_DATA_PATH = Path(
    "data/04_processed/processed_data.csv"
)

TRAIN_DATA_DIRECTORY = Path(
    "data/05_train"
)

TEST_DATA_DIRECTORY = Path(
    "data/06_test"
)

# =============================================================================
# 4. Directory Paths
# =============================================================================

REPORT_DIRECTORY = Path(
    "reports"
)

MODEL_DIRECTORY = Path(
    "models"
)

# =============================================================================
# 5. Figure Directories
# =============================================================================

EDA_FIGURE_DIRECTORY = Path(
    "figures/eda"
)

PREPROCESSING_FIGURE_DIRECTORY = Path(
    "figures/preprocessing"
)

FEATURE_ENGINEERING_FIGURE_DIRECTORY = Path(
    "figures/feature_engineering"
)

MODEL_BUILDING_FIGURE_DIRECTORY = Path(
    "figures/model_building"
)

HYPERPARAMETER_TUNING_FIGURE_DIRECTORY = Path(
    "figures/hyperparameter_tuning"
)

MODEL_EVALUATION_FIGURE_DIRECTORY = Path(
    "figures/model_evaluation"
)

ERROR_ANALYSIS_FIGURE_DIRECTORY = Path(
    "figures/error_analysis"
)

# =============================================================================
# 6. Feature Lists
# =============================================================================

NUMERICAL_FEATURES = [

    "attendance",

    "cgpa",

    "avg_current_grade",

    "certificates",

    "internships",

    "activity_score",

    "gpa_sem1",

    "gpa_sem2",

]

CATEGORICAL_FEATURES = [

    "department",

    "year",

    "gender",

    "residence",

    "school_type",

    "extra_curricular",

    "library_usage",

    "project_involvement",

    "grade_trend",

]

# =============================================================================
# 7. Target Feature
# =============================================================================

TARGET_FEATURE = "risk_level"

# =============================================================================
# 8. Train-Test Split Settings
# =============================================================================

TEST_SIZE = 0.20

# =============================================================================
# 9. Model Parameters
# =============================================================================

N_ESTIMATORS = 200

N_NEIGHBORS = 5

MAX_ITER = 1000

CV_FOLDS = 5

# =============================================================================
# 10. Saved Models
# =============================================================================

LOGISTIC_REGRESSION_MODEL_PATH = (
    MODEL_DIRECTORY / "logistic_regression.pkl"
)

DECISION_TREE_MODEL_PATH = (
    MODEL_DIRECTORY / "decision_tree.pkl"
)

RANDOM_FOREST_MODEL_PATH = (
    MODEL_DIRECTORY / "random_forest.pkl"
)

KNN_MODEL_PATH = (
    MODEL_DIRECTORY / "knn.pkl"
)

SVM_MODEL_PATH = (
    MODEL_DIRECTORY / "svm.pkl"
)

NAIVE_BAYES_MODEL_PATH = (
    MODEL_DIRECTORY / "naive_bayes.pkl"
)

GRADIENT_BOOSTING_MODEL_PATH = (
    MODEL_DIRECTORY / "gradient_boosting.pkl"
)

BEST_MODEL_PATH = (
    MODEL_DIRECTORY / "best_model.pkl"
)

# =============================================================================
# 11. Model Reports
# =============================================================================

MODEL_COMPARISON_REPORT = (
    REPORT_DIRECTORY / "model_comparison.csv"
)

CROSS_VALIDATION_REPORT = (
    REPORT_DIRECTORY / "cross_validation.csv"
)

TRAINING_TIME_REPORT = (
    REPORT_DIRECTORY / "training_time.csv"
)

MODEL_SUMMARY_REPORT = (
    REPORT_DIRECTORY / "model_summary.csv"
)

# =============================================================================
# 12. Hyperparameter Tuning Settings
# =============================================================================

GRID_SEARCH_CV = 5

RANDOM_SEARCH_ITERATIONS = 20

SCORING_METRIC = "accuracy"

# =============================================================================
# 13. Tuned Models
# =============================================================================

TUNED_DECISION_TREE_MODEL_PATH = (
    MODEL_DIRECTORY / "tuned_decision_tree.pkl"
)

TUNED_RANDOM_FOREST_MODEL_PATH = (
    MODEL_DIRECTORY / "tuned_random_forest.pkl"
)

TUNED_SVM_MODEL_PATH = (
    MODEL_DIRECTORY / "tuned_svm.pkl"
)

TUNED_GRADIENT_BOOSTING_MODEL_PATH = (
    MODEL_DIRECTORY / "tuned_gradient_boosting.pkl"
)

BEST_TUNED_MODEL_PATH = (
    MODEL_DIRECTORY / "best_tuned_model.pkl"
)

# =============================================================================
# 14. Hyperparameter Reports
# =============================================================================

GRID_SEARCH_REPORT = (
    REPORT_DIRECTORY / "grid_search_results.csv"
)

RANDOM_SEARCH_REPORT = (
    REPORT_DIRECTORY / "randomized_search_results.csv"
)

BEST_PARAMETERS_REPORT = (
    REPORT_DIRECTORY / "best_hyperparameters.csv"
)

TUNED_MODEL_COMPARISON_REPORT = (
    REPORT_DIRECTORY / "tuned_model_comparison.csv"
)

# =============================================================================
# 15. Model Evaluation Reports
# =============================================================================

MODEL_EVALUATION_REPORT = (
    REPORT_DIRECTORY / "model_evaluation_report.md"
)

MODEL_EVALUATION_METRICS = (
    REPORT_DIRECTORY / "evaluation_metrics.csv"
)

CLASSIFICATION_REPORT_PATH = (
    REPORT_DIRECTORY / "classification_report.csv"
)

CONFUSION_MATRIX_REPORT = (
    REPORT_DIRECTORY / "confusion_matrix.csv"
)

FEATURE_IMPORTANCE_REPORT = (
    REPORT_DIRECTORY / "feature_importance.csv"
)

# =============================================================================
# 16. Error Analysis Reports
# =============================================================================

MISCLASSIFIED_DATA_REPORT = (
    REPORT_DIRECTORY / "misclassified_samples.csv"
)

ERROR_DISTRIBUTION_REPORT = (
    REPORT_DIRECTORY / "error_distribution.csv"
)

ERROR_CONFUSION_MATRIX_REPORT = (
    REPORT_DIRECTORY / "error_confusion_matrix.csv"
)

FALSE_PREDICTION_REPORT = (
    REPORT_DIRECTORY / "false_prediction_analysis.csv"
)

ERROR_ANALYSIS_REPORT = (
    REPORT_DIRECTORY / "error_analysis_report.md"
)