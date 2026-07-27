"""
===============================================================================
File Name   : model_building.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
This module trains multiple Machine Learning models,
evaluates their performance, performs cross-validation,
compares the models, and saves the trained models.

The module includes:

1. Dataset Overview
2. Model Initialization
3. Model Training
4. Model Prediction
5. Model Performance Evaluation
6. Cross Validation
7. Model Comparison
8. Save Trained Models
9. Generate Model Report
10. Model Building Summary

Target Variable
---------------
risk_level

===============================================================================
"""

# =============================================================================
# 1. Import Libraries
# =============================================================================

import warnings
import time
import joblib

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from sklearn.linear_model import LogisticRegression

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)

from sklearn.neighbors import KNeighborsClassifier

from sklearn.svm import SVC

from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from sklearn.model_selection import (
    cross_val_score,
)

# =============================================================================
# 2. Import Project Configuration
# =============================================================================

from config.config import (

    RANDOM_STATE,

    N_ESTIMATORS,

    N_NEIGHBORS,

    MAX_ITER,

    CV_FOLDS,

    REPORT_DIRECTORY,

    MODEL_DIRECTORY,

    MODEL_BUILDING_FIGURE_DIRECTORY,

    MODEL_COMPARISON_REPORT,

    CROSS_VALIDATION_REPORT,

    TRAINING_TIME_REPORT,

    MODEL_SUMMARY_REPORT,

    LOGISTIC_REGRESSION_MODEL_PATH,

    DECISION_TREE_MODEL_PATH,

    RANDOM_FOREST_MODEL_PATH,

    KNN_MODEL_PATH,

    SVM_MODEL_PATH,

    NAIVE_BAYES_MODEL_PATH,

    GRADIENT_BOOSTING_MODEL_PATH,

    BEST_MODEL_PATH,

)

# =============================================================================
# 3. Configure Environment
# =============================================================================

warnings.filterwarnings("ignore")

plt.style.use("ggplot")

sns.set_theme(style="whitegrid")

# =============================================================================
# Create Project Directories
# =============================================================================

MODEL_DIRECTORY.mkdir(

    parents=True,

    exist_ok=True,

)

MODEL_BUILDING_FIGURE_DIRECTORY.mkdir(

    parents=True,

    exist_ok=True,

)

REPORT_DIRECTORY.mkdir(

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
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """
    Display information about the training
    and testing datasets.
    """

    print_section("Dataset Overview")

    print(f"Training Samples : {len(X_train)}")

    print(f"Testing Samples  : {len(X_test)}")

    print(f"\nX_train Shape : {X_train.shape}")

    print(f"X_test Shape  : {X_test.shape}")

    print(f"y_train Shape : {y_train.shape}")

    print(f"y_test Shape  : {y_test.shape}")

    print("\nFeature Names\n")

    for index, column in enumerate(
        X_train.columns,
        start=1,
    ):

        print(f"{index}. {column}")

    print("\nTraining Target Distribution\n")

    print(y_train.value_counts())

    print("\nTesting Target Distribution\n")

    print(y_test.value_counts())


# =============================================================================
# 6. Model Initialization
# =============================================================================

def initialize_models() -> dict:
    """
    Initialize all machine learning models.
    """

    print_section("Model Initialization")

    models = {

        "Logistic Regression": LogisticRegression(

            random_state=RANDOM_STATE,

            max_iter=MAX_ITER,

        ),

        "Decision Tree": DecisionTreeClassifier(

            random_state=RANDOM_STATE,

        ),

        "Random Forest": RandomForestClassifier(

            n_estimators=N_ESTIMATORS,

            random_state=RANDOM_STATE,

        ),

        "K-Nearest Neighbors": KNeighborsClassifier(

            n_neighbors=N_NEIGHBORS,

        ),

        "Support Vector Machine": SVC(

            probability=True,

            random_state=RANDOM_STATE,

        ),

        "Naive Bayes": GaussianNB(),

        "Gradient Boosting": GradientBoostingClassifier(

            random_state=RANDOM_STATE,

        ),

    }

    print("\nInitialized Models\n")

    for index, model_name in enumerate(
        models.keys(),
        start=1,
    ):

        print(f"{index}. {model_name}")

    print("\nTotal Models :", len(models))

    return models


# =============================================================================
# 7. Train Individual Models
# =============================================================================

def train_models(
    models: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[dict, pd.DataFrame]:
    """
    Train all machine learning models.
    """

    print_section("Model Training")

    trained_models = {}

    training_time_summary = []

    for model_name, model in models.items():

        print(f"\nTraining : {model_name}")

        start_time = time.time()

        model.fit(

            X_train,

            y_train,

        )

        end_time = time.time()

        elapsed_time = end_time - start_time

        trained_models[model_name] = model

        training_time_summary.append({

            "Model": model_name,

            "Training Time (Seconds)": round(

                elapsed_time,

                4,

            )

        })

        print(

            f"Completed : {model_name}"

        )

        print(

            f"Training Time : "

            f"{elapsed_time:.4f} Seconds"

        )

    # -------------------------------------------------------------------------
    # Training Time Report
    # -------------------------------------------------------------------------

    training_time_report = pd.DataFrame(

        training_time_summary

    )

    training_time_report = training_time_report.sort_values(

        by="Training Time (Seconds)"

    )

    save_dataframe(

        training_time_report,

        TRAINING_TIME_REPORT,

    )

    print(

        "\nTraining Time Report Saved Successfully."

    )

    return (

        trained_models,

        training_time_report,

    )


# =============================================================================
# 8. Model Prediction and Performance Evaluation
# =============================================================================

def evaluate_models(
    trained_models: dict,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[dict, pd.DataFrame]:
    """
    Evaluate all trained machine learning models.
    """

    print_section("Model Performance Evaluation")

    model_predictions = {}

    evaluation_summary = []

    for model_name, model in trained_models.items():

        print(f"\nEvaluating : {model_name}")

        # ---------------------------------------------------------------------
        # Prediction
        # ---------------------------------------------------------------------

        predictions = model.predict(X_test)

        model_predictions[model_name] = predictions

        # ---------------------------------------------------------------------
        # Accuracy
        # ---------------------------------------------------------------------

        accuracy = accuracy_score(

            y_test,

            predictions,

        )

        # ---------------------------------------------------------------------
        # Classification Report
        # ---------------------------------------------------------------------

        report = classification_report(

            y_test,

            predictions,

            output_dict=True,

            zero_division=0,

        )

        # ---------------------------------------------------------------------
        # Confusion Matrix
        # ---------------------------------------------------------------------

        confusion = confusion_matrix(

            y_test,

            predictions,

        )

        # ---------------------------------------------------------------------
        # Performance Summary
        # ---------------------------------------------------------------------

        evaluation_summary.append({

            "Model": model_name,

            "Accuracy": round(accuracy, 4),

            "Precision": round(

                report["weighted avg"]["precision"],

                4,

            ),

            "Recall": round(

                report["weighted avg"]["recall"],

                4,

            ),

            "F1 Score": round(

                report["weighted avg"]["f1-score"],

                4,

            ),

        })

        print(f"Accuracy  : {accuracy:.4f}")

        print("\nConfusion Matrix")

        print(confusion)

    # -------------------------------------------------------------------------
    # Model Comparison Report
    # -------------------------------------------------------------------------

    evaluation_report = pd.DataFrame(

        evaluation_summary

    )

    evaluation_report = evaluation_report.sort_values(

        by="Accuracy",

        ascending=False,

    )

    save_dataframe(

        evaluation_report,

        MODEL_COMPARISON_REPORT,

    )

    print(

        "\nModel Comparison Report Saved Successfully."

    )

    return (

        model_predictions,

        evaluation_report,

    )


# =============================================================================
# 9. Best Model Selection
# =============================================================================

def select_best_model(
    trained_models: dict,
    evaluation_report: pd.DataFrame,
):
    """
    Select the best performing model.
    """

    print_section("Best Model Selection")

    best_model_name = evaluation_report.iloc[0]["Model"]

    best_accuracy = evaluation_report.iloc[0]["Accuracy"]

    best_model = trained_models[best_model_name]

    print(f"Best Model : {best_model_name}")

    print(f"Accuracy   : {best_accuracy:.4f}")

    return (

        best_model_name,

        best_model,

    )

# =============================================================================
# 10. Cross Validation
# =============================================================================

def cross_validation_analysis(
    trained_models: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """
    Perform K-Fold Cross Validation
    for all trained models.
    """

    print_section("Cross Validation")

    cross_validation_summary = []

    for model_name, model in trained_models.items():

        print(f"\nCross Validating : {model_name}")

        scores = cross_val_score(

            estimator=model,

            X=X_train,

            y=y_train,

            cv=CV_FOLDS,

            scoring="accuracy",

            n_jobs=-1,

        )

        cross_validation_summary.append({

            "Model": model_name,

            "Mean Accuracy": round(scores.mean(), 4),

            "Standard Deviation": round(scores.std(), 4),

            "Minimum Accuracy": round(scores.min(), 4),

            "Maximum Accuracy": round(scores.max(), 4),

        })

        print(f"Mean Accuracy : {scores.mean():.4f}")

        print(f"Standard Deviation : {scores.std():.4f}")

    cross_validation_report = pd.DataFrame(

        cross_validation_summary

    )

    cross_validation_report = cross_validation_report.sort_values(

        by="Mean Accuracy",

        ascending=False,

    )

    save_dataframe(

        cross_validation_report,

        CROSS_VALIDATION_REPORT,

    )

    print("\nCross Validation Report Saved Successfully.")

    return cross_validation_report


# =============================================================================
# 11. Save Trained Models
# =============================================================================

def save_trained_models(
    trained_models: dict,
    best_model_name: str,
) -> None:
    """
    Save all trained models.
    """

    print_section("Save Trained Models")

    model_paths = {

        "Logistic Regression": LOGISTIC_REGRESSION_MODEL_PATH,

        "Decision Tree": DECISION_TREE_MODEL_PATH,

        "Random Forest": RANDOM_FOREST_MODEL_PATH,

        "K-Nearest Neighbors": KNN_MODEL_PATH,

        "Support Vector Machine": SVM_MODEL_PATH,

        "Naive Bayes": NAIVE_BAYES_MODEL_PATH,

        "Gradient Boosting": GRADIENT_BOOSTING_MODEL_PATH,

    }

    for model_name, model in trained_models.items():

        joblib.dump(

            model,

            model_paths[model_name],

        )

        print(f"Saved : {model_name}")

    joblib.dump(

        trained_models[best_model_name],

        BEST_MODEL_PATH,

    )

    print("\nBest Model Saved Successfully.")



# =============================================================================
# 12. Model Building Summary
# =============================================================================

def model_building_summary(
    evaluation_report: pd.DataFrame,
    cross_validation_report: pd.DataFrame,
    best_model_name: str,
) -> None:
    """
    Display the summary of model building.
    """

    print_section("Model Building Summary")

    print("\nBest Model")

    print(f"Model Name : {best_model_name}")

    best_accuracy = evaluation_report.loc[

        evaluation_report["Model"] == best_model_name,

        "Accuracy",

    ].values[0]

    print(f"Accuracy : {best_accuracy:.4f}")

    best_cv_accuracy = cross_validation_report.loc[

        cross_validation_report["Model"] == best_model_name,

        "Mean Accuracy",

    ].values[0]

    print(f"Cross Validation Accuracy : {best_cv_accuracy:.4f}")

    print("\nModel Ranking\n")

    print(evaluation_report)

    print("\nModel Building Completed Successfully.")


# =============================================================================
# 13. Generate Model Building Report
# =============================================================================

def generate_model_building_report(
    evaluation_report: pd.DataFrame,
    cross_validation_report: pd.DataFrame,
    training_time_report: pd.DataFrame,
    best_model_name: str,
) -> None:
    """
    Generate Model Building Report.
    """

    print_section("Generate Model Building Report")

    report = [

        "# Model Building Report\n\n",

        "## Best Model\n\n",

        f"- Model : {best_model_name}\n",

        f"- Accuracy : {evaluation_report.iloc[0]['Accuracy']:.4f}\n\n",

        "## Generated Reports\n\n",

        "- model_comparison.csv\n",

        "- cross_validation.csv\n",

        "- training_time.csv\n",

        "- model_summary.csv\n\n",

        "## Saved Models\n\n",

        "- logistic_regression.pkl\n",

        "- decision_tree.pkl\n",

        "- random_forest.pkl\n",

        "- knn.pkl\n",

        "- svm.pkl\n",

        "- naive_bayes.pkl\n",

        "- gradient_boosting.pkl\n",

        "- best_model.pkl\n",

    ]

    report_path = REPORT_DIRECTORY / "model_building_report.md"

    with open(

        report_path,

        "w",

        encoding="utf-8",

    ) as file:

        file.writelines(report)

    print("\nModel Building Report Generated Successfully.")

# =============================================================================
# 14. Run Complete Model Building
# =============================================================================

def run_model_building(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
):
    """
    Execute complete model building pipeline.
    """

    print("\nStarting Model Building...\n")

    # -------------------------------------------------------------------------
    # Dataset Overview
    # -------------------------------------------------------------------------

    dataset_overview(

        X_train,

        X_test,

        y_train,

        y_test,

    )

    # -------------------------------------------------------------------------
    # Initialize Models
    # -------------------------------------------------------------------------

    models = initialize_models()

    # -------------------------------------------------------------------------
    # Train Models
    # -------------------------------------------------------------------------

    trained_models, training_time_report = train_models(

        models,

        X_train,

        y_train,

    )

    # -------------------------------------------------------------------------
    # Evaluate Models
    # -------------------------------------------------------------------------

    model_predictions, evaluation_report = evaluate_models(

        trained_models,

        X_test,

        y_test,

    )

    # -------------------------------------------------------------------------
    # Select Best Model
    # -------------------------------------------------------------------------

    best_model_name, best_model = select_best_model(

        trained_models,

        evaluation_report,

    )

    # -------------------------------------------------------------------------
    # Cross Validation
    # -------------------------------------------------------------------------

    cross_validation_report = cross_validation_analysis(

        trained_models,

        X_train,

        y_train,

    )

    # -------------------------------------------------------------------------
    # Save Models
    # -------------------------------------------------------------------------

    save_trained_models(

        trained_models,

        best_model_name,

    )

    # -------------------------------------------------------------------------
    # Summary
    # -------------------------------------------------------------------------

    model_building_summary(

        evaluation_report,

        cross_validation_report,

        best_model_name,

    )

    # -------------------------------------------------------------------------
    # Report
    # -------------------------------------------------------------------------

    generate_model_building_report(

        evaluation_report,

        cross_validation_report,

        training_time_report,

        best_model_name,

    )

    print("\n" + "=" * 80)

    print("MODEL BUILDING COMPLETED SUCCESSFULLY")

    print("=" * 80)

    return (

        trained_models,

        best_model,

        evaluation_report,

        cross_validation_report,

    )

