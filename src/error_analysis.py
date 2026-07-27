"""
===============================================================================
File Name   : error_analysis.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
This module performs detailed error analysis on the best tuned
machine learning model.

The module includes:

1. Dataset Overview
2. Load Best Tuned Model
3. Generate Predictions
4. Misclassified Sample Analysis
5. Error Distribution Analysis
6. Confusion Error Analysis
7. False Positive & False Negative Analysis
8. Feature-wise Error Analysis
9. Save Error Samples
10. Error Analysis Summary
11. Generate Error Analysis Report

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

    confusion_matrix,

)

# =============================================================================
# 2. Import Project Configuration
# =============================================================================

from config.config import (

    FIGURE_SIZE,

    DPI,

    REPORT_DIRECTORY,

    MODEL_DIRECTORY,

    BEST_TUNED_MODEL_PATH,

    ERROR_ANALYSIS_FIGURE_DIRECTORY,

    MISCLASSIFIED_DATA_REPORT,

    ERROR_DISTRIBUTION_REPORT,

    ERROR_ANALYSIS_REPORT,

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

ERROR_ANALYSIS_FIGURE_DIRECTORY.mkdir(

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

    print("\nBest Tuned Model Loaded Successfully.")

    print(f"\nModel Type : {type(model).__name__}")

    return model


# =============================================================================
# 7. Generate Predictions
# =============================================================================

def generate_predictions(
    model,
    X_test: pd.DataFrame,
) -> tuple:
    """
    Generate predictions using the best tuned model.
    """

    print_section("Generate Predictions")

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

    print("\nPrediction Generation Completed Successfully.")

    print(f"\nTotal Predictions : {len(predictions)}")

    if probability_scores is not None:

        print(

            f"\nProbability Shape : "

            f"{probability_scores.shape}"

        )

    return (

        predictions,

        probability_scores,

    )

# =============================================================================
# 8. Misclassified Sample Analysis
# =============================================================================

def misclassified_sample_analysis(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    predictions,
) -> pd.DataFrame:
    """
    Identify and save all misclassified samples.
    """

    print_section("Misclassified Sample Analysis")

    results = X_test.copy()

    results["Actual"] = y_test.values

    results["Predicted"] = predictions

    results["Prediction Status"] = (

        results["Actual"] == results["Predicted"]

    )

    misclassified_samples = results[

        results["Prediction Status"] == False

    ]

    print(

        f"\nTotal Misclassified Samples : "

        f"{len(misclassified_samples)}"

    )

    save_dataframe(

        misclassified_samples,

        MISCLASSIFIED_DATA_REPORT,

    )

    print(

        "\nMisclassified Samples Saved Successfully."

    )

    return misclassified_samples


# =============================================================================
# 9. Error Distribution Analysis
# =============================================================================

def error_distribution_analysis(
    misclassified_samples: pd.DataFrame,
) -> pd.DataFrame:
    """
    Analyze distribution of prediction errors.
    """

    print_section("Error Distribution Analysis")

    error_distribution = (

        misclassified_samples["Actual"]

        .value_counts()

        .sort_index()

    )

    error_report = pd.DataFrame({

        "Class": error_distribution.index,

        "Misclassified Samples": error_distribution.values,

    })

    print(error_report)

    save_dataframe(

        error_report,

        ERROR_DISTRIBUTION_REPORT,

    )

    plt.figure(figsize=FIGURE_SIZE)

    sns.barplot(

        data=error_report,

        x="Class",

        y="Misclassified Samples",

        palette="viridis",

    )

    plt.title("Error Distribution")

    plt.xlabel("Actual Class")

    plt.ylabel("Number of Errors")

    save_figure(

        "error_distribution.png",

        ERROR_ANALYSIS_FIGURE_DIRECTORY,

        DPI,

    )

    print(

        "\nError Distribution Report Saved Successfully."

    )

    return error_report

# =============================================================================
# 10. Confusion Error Analysis
# =============================================================================

def confusion_error_analysis(
    y_test: pd.Series,
    predictions,
) -> pd.DataFrame:
    """
    Analyze confusion between actual and predicted classes.
    """

    print_section("Confusion Error Analysis")

    confusion = confusion_matrix(

        y_test,

        predictions,

    )

    confusion_df = pd.DataFrame(

        confusion,

        index=sorted(y_test.unique()),

        columns=sorted(y_test.unique()),

    )

    print("\nConfusion Matrix\n")

    print(confusion_df)

    save_dataframe(

        confusion_df,

        REPORT_DIRECTORY /
        "error_confusion_matrix.csv",

    )

    plt.figure(figsize=FIGURE_SIZE)

    sns.heatmap(

        confusion_df,

        annot=True,

        fmt="d",

        cmap="Blues",

    )

    plt.title("Confusion Error Matrix")

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    save_figure(

        "confusion_error_matrix.png",

        ERROR_ANALYSIS_FIGURE_DIRECTORY,

        DPI,

    )

    print("\nConfusion Error Analysis Completed.")

    return confusion_df


# =============================================================================
# 11. False Prediction Analysis
# =============================================================================

def false_prediction_analysis(
    misclassified_samples: pd.DataFrame,
) -> pd.DataFrame:
    """
    Analyze actual and predicted class combinations
    for incorrect predictions.
    """

    print_section("False Prediction Analysis")

    false_prediction_report = (

        misclassified_samples

        .groupby(

            ["Actual", "Predicted"]

        )

        .size()

        .reset_index(

            name="Count"

        )

    )

    print(false_prediction_report)

    save_dataframe(

        false_prediction_report,

        REPORT_DIRECTORY /
        "false_prediction_analysis.csv",

    )

    plt.figure(figsize=FIGURE_SIZE)

    sns.barplot(

        data=false_prediction_report,

        x="Actual",

        y="Count",

        hue="Predicted",

    )

    plt.title("False Prediction Distribution")

    plt.xlabel("Actual Class")

    plt.ylabel("Misclassified Samples")

    save_figure(

        "false_prediction_distribution.png",

        ERROR_ANALYSIS_FIGURE_DIRECTORY,

        DPI,

    )

    print(

        "\nFalse Prediction Analysis Completed."

    )

    return false_prediction_report


# =============================================================================
# 12. Feature-wise Error Analysis
# =============================================================================

def feature_wise_error_analysis(
    misclassified_samples: pd.DataFrame,
) -> None:
    """
    Analyze numerical feature distributions
    among misclassified samples.
    """

    print_section("Feature-wise Error Analysis")

    for feature in misclassified_samples.columns:

        if feature in [

            "Actual",

            "Predicted",

            "Prediction Status",

        ]:

            continue

        if pd.api.types.is_numeric_dtype(

            misclassified_samples[feature]

        ):

            plt.figure(figsize=FIGURE_SIZE)

            sns.histplot(

                misclassified_samples[feature],

                bins=20,

                kde=True,

                color="tomato",

            )

            plt.title(

                f"Error Distribution - {feature}"

            )

            plt.xlabel(feature)

            plt.ylabel("Frequency")

            save_figure(

                f"{feature}_error_distribution.png",

                ERROR_ANALYSIS_FIGURE_DIRECTORY,

                DPI,

            )

            print(

                f"{feature} Error Distribution Saved."

            )

    print("\nFeature-wise Error Analysis Completed.")


# =============================================================================
# 13. Save Error Samples
# =============================================================================

def save_error_samples(
    misclassified_samples: pd.DataFrame,
) -> None:
    """
    Save misclassified samples.
    """

    print_section("Save Error Samples")

    save_dataframe(

        misclassified_samples,

        MISCLASSIFIED_DATA_REPORT,

    )

    print(

        "\nMisclassified Samples Saved Successfully."

    )


# =============================================================================
# 14. Error Analysis Summary
# =============================================================================

def error_analysis_summary(
    error_report: pd.DataFrame,
    misclassified_samples: pd.DataFrame,
) -> None:
    """
    Display error analysis summary.
    """

    print_section("Error Analysis Summary")

    total_errors = len(

        misclassified_samples

    )

    print(f"Total Errors : {total_errors}")

    print("\nError Distribution\n")

    print(error_report)

    print("\nError Analysis Completed Successfully.")


# =============================================================================
# 15. Generate Error Analysis Report
# =============================================================================

def generate_error_analysis_report(
    error_report: pd.DataFrame,
    misclassified_samples: pd.DataFrame,
) -> None:
    """
    Generate Error Analysis Report.
    """

    print_section("Generate Error Analysis Report")

    report = [

        "# Error Analysis Report\n\n",

        "## Summary\n\n",

        f"- Total Misclassified Samples : {len(misclassified_samples)}\n\n",

        "## Generated Reports\n\n",

        "- misclassified_samples.csv\n",

        "- error_distribution.csv\n",

        "- error_confusion_matrix.csv\n",

        "- false_prediction_analysis.csv\n\n",

        "## Generated Figures\n\n",

        "- error_distribution.png\n",

        "- confusion_error_matrix.png\n",

        "- false_prediction_distribution.png\n",

        "- feature-wise error distribution plots\n",

    ]

    with open(

        ERROR_ANALYSIS_REPORT,

        "w",

        encoding="utf-8",

    ) as file:

        file.writelines(

            report

        )

    print(

        "\nError Analysis Report Generated Successfully."

    )


# =============================================================================
# 16. Run Complete Error Analysis
# =============================================================================

def run_error_analysis(
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple:
    """
    Execute complete error analysis pipeline.
    """

    print(

        "\nStarting Error Analysis...\n"

    )

    dataset_overview(

        X_test,

        y_test,

    )

    model = load_best_model()

    predictions, probability_scores = (

        generate_predictions(

            model,

            X_test,

        )

    )

    misclassified_samples = (

        misclassified_sample_analysis(

            X_test,

            y_test,

            predictions,

        )

    )

    error_report = (

        error_distribution_analysis(

            misclassified_samples,

        )

    )

    confusion_error_analysis(

        y_test,

        predictions,

    )

    false_prediction_report = (

        false_prediction_analysis(

            misclassified_samples,

        )

    )

    feature_wise_error_analysis(

        misclassified_samples,

    )

    save_error_samples(

        misclassified_samples,

    )

    error_analysis_summary(

        error_report,

        misclassified_samples,

    )

    generate_error_analysis_report(

        error_report,

        misclassified_samples,

    )

    print("\n" + "=" * 80)

    print("ERROR ANALYSIS COMPLETED SUCCESSFULLY")

    print("=" * 80)

    return (

        misclassified_samples,

        error_report,

        false_prediction_report,

    )

