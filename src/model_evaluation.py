"""
===============================================================================
File Name   : model_evaluation.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
This module evaluates the best tuned machine learning model
using various performance metrics and visualization techniques.

The module includes:

1. Dataset Overview
2. Load Best Tuned Model
3. Model Prediction
4. Classification Metrics
5. Confusion Matrix Analysis
6. ROC Curve Analysis
7. Precision-Recall Curve
8. Learning Curve
9. Feature Importance Analysis
10. Model Evaluation Summary
11. Generate Model Evaluation Report

Target Variable
---------------
risk_level

===============================================================================
"""

# =============================================================================
# 1. Import Libraries
# =============================================================================

import warnings
import joblib

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.metrics import (

    accuracy_score,

    precision_score,

    recall_score,

    f1_score,

    classification_report,

    confusion_matrix,

    ConfusionMatrixDisplay,

    roc_curve,

    roc_auc_score,

    precision_recall_curve,

    average_precision_score,

)

from sklearn.model_selection import (

    learning_curve,

)

# =============================================================================
# 2. Import Project Configuration
# =============================================================================

from config.config import (

    FIGURE_SIZE,

    DPI,

    RANDOM_STATE,

    REPORT_DIRECTORY,

    MODEL_DIRECTORY,

    MODEL_EVALUATION_FIGURE_DIRECTORY,

    BEST_TUNED_MODEL_PATH,

    MODEL_EVALUATION_REPORT,

    MODEL_EVALUATION_METRICS,

)

# =============================================================================
# 3. Configure Environment
# =============================================================================

warnings.filterwarnings("ignore")

plt.style.use("ggplot")

sns.set_theme(style="whitegrid")

REPORT_DIRECTORY.mkdir(

    parents=True,

    exist_ok=True,

)

MODEL_DIRECTORY.mkdir(

    parents=True,

    exist_ok=True,

)

MODEL_EVALUATION_FIGURE_DIRECTORY.mkdir(

    parents=True,

    exist_ok=True,

)

# =============================================================================
# 4. Import Utility Functions
# =============================================================================

from src.utils import (

    print_section,

    save_dataframe,

    save_figure,

)

# =============================================================================
# 5. Dataset Overview
# =============================================================================

def dataset_overview(
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """
    Display information about the testing dataset.
    """

    print_section("Dataset Overview")

    print(f"Testing Samples : {len(X_test)}")

    print(f"\nX_test Shape : {X_test.shape}")

    print(f"y_test Shape : {y_test.shape}")

    print(f"\nNumber of Features : {X_test.shape[1]}")

    print("\nFeature Names\n")

    for index, column in enumerate(
        X_test.columns,
        start=1,
    ):

        print(f"{index}. {column}")

    print("\nTarget Distribution\n")

    print(y_test.value_counts())


# =============================================================================
# 6. Load Best Tuned Model
# =============================================================================

def load_best_model():
    """
    Load the best tuned machine learning model.
    """

    print_section("Load Best Tuned Model")

    model = joblib.load(

        BEST_TUNED_MODEL_PATH,

    )

    print(

        f"\nBest Model Loaded Successfully"

    )

    print(f"\nModel Type : {type(model).__name__}")

    return model


# =============================================================================
# 7. Model Prediction
# =============================================================================

def model_prediction(
    model,
    X_test: pd.DataFrame,
) -> tuple:
    """
    Generate predictions using the best tuned model.
    """

    print_section("Model Prediction")

    predictions = model.predict(

        X_test,

    )

    probability_scores = None

    if hasattr(

        model,

        "predict_proba",

    ):

        probability_scores = model.predict_proba(

            X_test,

        )

    print("\nPrediction Completed Successfully.")

    print(f"\nTotal Predictions : {len(predictions)}")

    return (

        predictions,

        probability_scores,

    )

# =============================================================================
# 8. Classification Metrics
# =============================================================================

def classification_metrics(
    y_test: pd.Series,
    predictions,
) -> pd.DataFrame:
    """
    Calculate classification evaluation metrics.
    """

    print_section("Classification Metrics")

    accuracy = accuracy_score(

        y_test,

        predictions,

    )

    precision = precision_score(

        y_test,

        predictions,

        average="weighted",

        zero_division=0,

    )

    recall = recall_score(

        y_test,

        predictions,

        average="weighted",

        zero_division=0,

    )

    f1 = f1_score(

        y_test,

        predictions,

        average="weighted",

        zero_division=0,

    )

    print(f"Accuracy  : {accuracy:.4f}")

    print(f"Precision : {precision:.4f}")

    print(f"Recall    : {recall:.4f}")

    print(f"F1 Score  : {f1:.4f}")

    metrics_report = pd.DataFrame({

        "Metric": [

            "Accuracy",

            "Precision",

            "Recall",

            "F1 Score",

        ],

        "Score": [

            accuracy,

            precision,

            recall,

            f1,

        ],

    })

    save_dataframe(

        metrics_report,

        MODEL_EVALUATION_METRICS,

    )

    print("\nEvaluation Metrics Saved Successfully.")

    return metrics_report


# =============================================================================
# 9. Classification Report
# =============================================================================

def generate_classification_report(
    y_test: pd.Series,
    predictions,
) -> pd.DataFrame:
    """
    Generate classification report.
    """

    print_section("Classification Report")

    report = classification_report(

        y_test,

        predictions,

        output_dict=True,

        zero_division=0,

    )

    report_df = pd.DataFrame(

        report,

    ).transpose()

    save_dataframe(

        report_df,

        REPORT_DIRECTORY /
        "classification_report.csv",

    )

    print(report_df)

    print("\nClassification Report Saved Successfully.")

    return report_df


# =============================================================================
# 10. Confusion Matrix Analysis
# =============================================================================

def confusion_matrix_analysis(
    y_test: pd.Series,
    predictions,
) -> pd.DataFrame:
    """
    Generate confusion matrix.
    """

    print_section("Confusion Matrix")

    confusion = confusion_matrix(

        y_test,

        predictions,

    )

    confusion_df = pd.DataFrame(

        confusion,

    )

    save_dataframe(

        confusion_df,

        REPORT_DIRECTORY /
        "confusion_matrix.csv",

    )

    plt.figure(figsize=FIGURE_SIZE)

    display = ConfusionMatrixDisplay(

        confusion_matrix=confusion,

    )

    display.plot(

        cmap="Blues",

        values_format="d",

    )

    plt.title("Confusion Matrix")

    save_figure(

        "confusion_matrix.png",

        MODEL_EVALUATION_FIGURE_DIRECTORY,

        DPI,

    )

    print("\nConfusion Matrix Saved Successfully.")

    return confusion_df


# =============================================================================
# 11. ROC Curve Analysis
# =============================================================================

def roc_curve_analysis(
    y_test: pd.Series,
    probability_scores,
) -> None:
    """
    Generate ROC Curve.
    """

    print_section("ROC Curve Analysis")

    if probability_scores is None:

        print("ROC Curve cannot be generated.")

        return

    # -------------------------------------------------------------------------
    # Binary Classification Only
    # -------------------------------------------------------------------------

    if probability_scores.shape[1] != 2:

        print("ROC Curve currently supports binary classification only.")

        return

    false_positive_rate, true_positive_rate, _ = roc_curve(

        y_test,

        probability_scores[:, 1],

    )

    roc_auc = roc_auc_score(

        y_test,

        probability_scores[:, 1],

    )

    plt.figure(figsize=FIGURE_SIZE)

    plt.plot(

        false_positive_rate,

        true_positive_rate,

        label=f"AUC = {roc_auc:.4f}",

        linewidth=2,

    )

    plt.plot(

        [0, 1],

        [0, 1],

        linestyle="--",

    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("ROC Curve")

    plt.legend()

    save_figure(

        "roc_curve.png",

        MODEL_EVALUATION_FIGURE_DIRECTORY,

        DPI,

    )

    print(f"\nROC AUC Score : {roc_auc:.4f}")

    print("\nROC Curve Saved Successfully.")


# =============================================================================
# 12. Precision Recall Curve
# =============================================================================

def precision_recall_curve_analysis(
    y_test: pd.Series,
    probability_scores,
) -> None:
    """
    Generate Precision-Recall Curve.
    """

    print_section("Precision Recall Curve")

    if probability_scores is None:

        print("Precision-Recall Curve cannot be generated.")

        return

    if probability_scores.shape[1] != 2:

        print(
            "Precision-Recall Curve currently supports binary classification only."
        )

        return

    precision, recall, _ = precision_recall_curve(

        y_test,

        probability_scores[:, 1],

    )

    average_precision = average_precision_score(

        y_test,

        probability_scores[:, 1],

    )

    plt.figure(figsize=FIGURE_SIZE)

    plt.plot(

        recall,

        precision,

        linewidth=2,

        label=f"AP = {average_precision:.4f}",

    )

    plt.xlabel("Recall")

    plt.ylabel("Precision")

    plt.title("Precision-Recall Curve")

    plt.legend()

    save_figure(

        "precision_recall_curve.png",

        MODEL_EVALUATION_FIGURE_DIRECTORY,

        DPI,

    )

    print(

        f"\nAverage Precision Score : "

        f"{average_precision:.4f}"

    )

    print("\nPrecision-Recall Curve Saved Successfully.")


# =============================================================================
# 13. Learning Curve
# =============================================================================

def learning_curve_analysis(
    model,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """
    Generate Learning Curve.
    """

    print_section("Learning Curve Analysis")

    train_sizes, train_scores, validation_scores = learning_curve(

        estimator=model,

        X=X_test,

        y=y_test,

        cv=5,

        scoring="accuracy",

        train_sizes=[

            0.1,

            0.3,

            0.5,

            0.7,

            1.0,

        ],

        n_jobs=-1,

    )

    train_mean = train_scores.mean(axis=1)

    validation_mean = validation_scores.mean(axis=1)

    plt.figure(figsize=FIGURE_SIZE)

    plt.plot(

        train_sizes,

        train_mean,

        marker="o",

        label="Training Accuracy",

    )

    plt.plot(

        train_sizes,

        validation_mean,

        marker="s",

        label="Validation Accuracy",

    )

    plt.xlabel("Training Samples")

    plt.ylabel("Accuracy")

    plt.title("Learning Curve")

    plt.legend()

    save_figure(

        "learning_curve.png",

        MODEL_EVALUATION_FIGURE_DIRECTORY,

        DPI,

    )

    print("\nLearning Curve Saved Successfully.")


# =============================================================================
# 14. Feature Importance Analysis
# =============================================================================

def feature_importance_analysis(
    model,
    X_test: pd.DataFrame,
) -> None:
    """
    Analyze feature importance of the trained model.
    """

    print_section("Feature Importance Analysis")

    if hasattr(model, "feature_importances_"):

        importance = pd.DataFrame({

            "Feature": X_test.columns,

            "Importance": model.feature_importances_,

        })

    elif hasattr(model, "coef_"):

        importance = pd.DataFrame({

            "Feature": X_test.columns,

            "Importance": model.coef_[0],

        })

    else:

        print(

            "\nFeature importance is not available "

            "for this model."

        )

        return

    importance = importance.sort_values(

        by="Importance",

        ascending=False,

    )

    save_dataframe(

        importance,

        REPORT_DIRECTORY /
        "feature_importance.csv",

    )

    plt.figure(figsize=FIGURE_SIZE)

    sns.barplot(

        data=importance,

        x="Importance",

        y="Feature",

        palette="viridis",

    )

    plt.title("Feature Importance")

    save_figure(

        "feature_importance.png",

        MODEL_EVALUATION_FIGURE_DIRECTORY,

        DPI,

    )

    print("\nFeature Importance Report Saved Successfully.")


# =============================================================================
# 15. Model Evaluation Summary
# =============================================================================

def model_evaluation_summary(
    metrics_report: pd.DataFrame,
) -> None:
    """
    Display model evaluation summary.
    """

    print_section("Model Evaluation Summary")

    print(metrics_report)

    print("\nModel Evaluation Completed Successfully.")


# =============================================================================
# 16. Generate Model Evaluation Report
# =============================================================================

def generate_model_evaluation_report(
    metrics_report: pd.DataFrame,
) -> None:
    """
    Generate Model Evaluation Report.
    """

    print_section("Generate Model Evaluation Report")

    report = [

        "# Model Evaluation Report\n\n",

        "## Evaluation Metrics\n\n",

    ]

    for _, row in metrics_report.iterrows():

        report.append(

            f"- {row['Metric']} : {row['Score']:.4f}\n"

        )

    report.extend([

        "\n## Generated Reports\n\n",

        "- evaluation_metrics.csv\n",

        "- classification_report.csv\n",

        "- confusion_matrix.csv\n",

        "- feature_importance.csv\n\n",

        "## Generated Figures\n\n",

        "- confusion_matrix.png\n",

        "- roc_curve.png\n",

        "- precision_recall_curve.png\n",

        "- learning_curve.png\n",

        "- feature_importance.png\n",

    ])

    with open(

        MODEL_EVALUATION_REPORT,

        "w",

        encoding="utf-8",

    ) as file:

        file.writelines(report)

    print("\nModel Evaluation Report Generated Successfully.")


# =============================================================================
# 17. Run Complete Model Evaluation
# =============================================================================

def run_model_evaluation(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """
    Execute complete model evaluation pipeline.
    """

    print("\nStarting Model Evaluation...\n")

    dataset_overview(

        X_test,

        y_test,

    )

    model = load_best_model()

    predictions, probability_scores = model_prediction(

        model,

        X_test,

    )

    metrics_report = classification_metrics(

        y_test,

        predictions,

    )

    generate_classification_report(

        y_test,

        predictions,

    )

    confusion_matrix_analysis(

        y_test,

        predictions,

    )

    roc_curve_analysis(

        y_test,

        probability_scores,

    )

    precision_recall_curve_analysis(

        y_test,

        probability_scores,

    )

    learning_curve_analysis(

        model,

        X_train,

        y_train,

    )

    feature_importance_analysis(

        model,

        X_test,

    )

    model_evaluation_summary(

        metrics_report,

    )

    generate_model_evaluation_report(

        metrics_report,

    )

    print("\n" + "=" * 80)

    print("MODEL EVALUATION COMPLETED SUCCESSFULLY")

    print("=" * 80)


