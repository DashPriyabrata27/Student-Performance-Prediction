"""
===============================================================================
File Name   : hyperparameter_tuning.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
This module performs hyperparameter tuning on machine learning
models using Grid Search and Randomized Search techniques.

The module includes:

1. Dataset Overview
2. Model Initialization
3. Hyperparameter Grid Definition
4. Grid Search Optimization
5. Randomized Search Optimization
6. Tuned Model Comparison
7. Save Tuned Models
8. Generate Hyperparameter Report
9. Hyperparameter Tuning Summary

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

from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
)

from sklearn.svm import SVC

from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
)

from sklearn.metrics import (
    accuracy_score,
)

# =============================================================================
# 2. Import Project Configuration
# =============================================================================

from config.config import (

    RANDOM_STATE,

    FIGURE_SIZE,

    DPI,

    GRID_SEARCH_CV,

    RANDOM_SEARCH_ITERATIONS,

    SCORING_METRIC,

    REPORT_DIRECTORY,

    MODEL_DIRECTORY,

    HYPERPARAMETER_TUNING_FIGURE_DIRECTORY,

    GRID_SEARCH_REPORT,

    RANDOM_SEARCH_REPORT,

    BEST_PARAMETERS_REPORT,

    TUNED_MODEL_COMPARISON_REPORT,

    TUNED_DECISION_TREE_MODEL_PATH,

    TUNED_RANDOM_FOREST_MODEL_PATH,

    TUNED_SVM_MODEL_PATH,

    TUNED_GRADIENT_BOOSTING_MODEL_PATH,

    BEST_TUNED_MODEL_PATH,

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

REPORT_DIRECTORY.mkdir(

    parents=True,

    exist_ok=True,

)

HYPERPARAMETER_TUNING_FIGURE_DIRECTORY.mkdir(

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

    print(f"\nNumber of Features : {X_train.shape[1]}")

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
# 6. Initialize Models for Hyperparameter Tuning
# =============================================================================

def initialize_models() -> dict:
    """
    Initialize machine learning models for
    hyperparameter tuning.
    """

    print_section("Model Initialization")

    models = {

        "Decision Tree": DecisionTreeClassifier(

            random_state=RANDOM_STATE,

        ),

        "Random Forest": RandomForestClassifier(

            random_state=RANDOM_STATE,

        ),

        "Support Vector Machine": SVC(

            probability=True,

            random_state=RANDOM_STATE,

        ),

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

    print(f"\nTotal Models : {len(models)}")

    return models


# =============================================================================
# 7. Define Hyperparameter Grids
# =============================================================================

def define_hyperparameter_grids() -> dict:
    """
    Define hyperparameter search spaces
    for all machine learning models.
    """

    print_section("Hyperparameter Grid Definition")

    parameter_grids = {

        # ---------------------------------------------------------------------
        # Decision Tree
        # ---------------------------------------------------------------------

        "Decision Tree": {

            "criterion": [

                "gini",

                "entropy",

            ],

            "max_depth": [

                5,

                10,

                20,

            ],

            "min_samples_split": [

                2,

                5,

            ],

            "min_samples_leaf": [

                1,

                2,

            ],

        },

        # ---------------------------------------------------------------------
        # Random Forest
        # ---------------------------------------------------------------------

        "Random Forest": {

            "n_estimators": [

                100,

                200,

            ],

            "max_depth": [

                10,

                20,

            ],

            "min_samples_split": [

                2,

                5,

            ],

            "min_samples_leaf": [

                1,

                2,

            ],

        },

        # ---------------------------------------------------------------------
        # Support Vector Machine
        # ---------------------------------------------------------------------

        "Support Vector Machine": {

            "C": [

                0.1,

                1,

                10,

            ],

            "kernel": [

                "linear",

                "rbf",

            ],

            "gamma": [

                "scale",

                "auto",

            ],

        },

        # ---------------------------------------------------------------------
        # Gradient Boosting
        # ---------------------------------------------------------------------

        "Gradient Boosting": {

            "n_estimators": [

                100,

                200,

            ],

            "learning_rate": [

                0.01,

                0.1,

            ],

            "max_depth": [

                3,

                5,

            ],

            "subsample": [

                0.8,

                1.0,

            ],

        },

    }

    print("\nHyperparameter Grids\n")

    for model_name, parameters in parameter_grids.items():

        print(f"\n{model_name}")

        print("-" * 60)

        for parameter, values in parameters.items():

            print(f"{parameter:<20}: {values}")

    print("\nHyperparameter Grids Created Successfully.")

    return parameter_grids


# =============================================================================
# 8. Perform Grid Search
# =============================================================================

def perform_grid_search(
    models: dict,
    parameter_grids: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[dict, pd.DataFrame]:
    """
    Perform Grid Search Hyperparameter Tuning
    for all machine learning models.
    """

    print_section("Grid Search Hyperparameter Tuning")

    tuned_models = {}

    grid_search_summary = []

    best_parameter_summary = []

    for model_name, model in models.items():

        print(f"\nGrid Search : {model_name}")

        start_time = time.perf_counter()

        grid_search = GridSearchCV(

            estimator=model,

            param_grid=parameter_grids[model_name],

            cv=GRID_SEARCH_CV,

            scoring=SCORING_METRIC,

            n_jobs=-1,

            verbose=1,

            refit=True,

        )

        grid_search.fit(

            X_train,

            y_train,

        )

        end_time = time.perf_counter()

        tuned_models[model_name] = (

            grid_search.best_estimator_

        )

        grid_search_summary.append({

            "Model": model_name,

            "Best Score": round(

                grid_search.best_score_,

                4,

            ),

            "Execution Time (Seconds)": round(

                end_time - start_time,

                4,

            ),

        })

        best_parameter_summary.append({

            "Model": model_name,

            "Best Parameters": str(

                grid_search.best_params_

            ),

        })

        print(

            f"\nBest Score : "

            f"{grid_search.best_score_:.4f}"

        )

        print("\nBest Parameters\n")

        print(grid_search.best_params_)

        print(

            f"\nExecution Time : "

            f"{end_time - start_time:.2f} Seconds"

        )

    # -------------------------------------------------------------------------
    # Grid Search Report
    # -------------------------------------------------------------------------

    grid_search_report = pd.DataFrame(

        grid_search_summary

    )

    grid_search_report.sort_values(

        by="Best Score",

        ascending=False,

        inplace=True,

    )

    save_dataframe(

        grid_search_report,

        GRID_SEARCH_REPORT,

    )

    # -------------------------------------------------------------------------
    # Best Parameter Report
    # -------------------------------------------------------------------------

    best_parameter_report = pd.DataFrame(

        best_parameter_summary

    )

    save_dataframe(

        best_parameter_report,

        BEST_PARAMETERS_REPORT,

    )

    print("\nGrid Search Report Saved Successfully.")

    print("Best Parameter Report Saved Successfully.")

    return (

        tuned_models,

        grid_search_report,

    )

# =============================================================================
# 9. Perform Randomized Search
# =============================================================================

def perform_randomized_search(
    models: dict,
    parameter_grids: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> tuple[dict, pd.DataFrame]:
    """
    Perform Randomized Search Hyperparameter Tuning
    for all machine learning models.
    """

    print_section("Randomized Search Hyperparameter Tuning")

    randomized_models = {}

    randomized_search_summary = []

    for model_name, model in models.items():

        print(f"\nRandomized Search : {model_name}")

        start_time = time.perf_counter()

        randomized_search = RandomizedSearchCV(

            estimator=model,

            param_distributions=parameter_grids[model_name],

            n_iter=RANDOM_SEARCH_ITERATIONS,

            scoring=SCORING_METRIC,

            cv=GRID_SEARCH_CV,

            random_state=RANDOM_STATE,

            n_jobs=-1,

            refit=True,

        )

        randomized_search.fit(

            X_train,

            y_train,

        )

        end_time = time.perf_counter()

        randomized_models[model_name] = (

            randomized_search.best_estimator_

        )

        randomized_search_summary.append({

            "Model": model_name,

            "Best Score": round(

                randomized_search.best_score_,

                4,

            ),

            "Execution Time (Seconds)": round(

                end_time - start_time,

                4,

            ),

            "Best Parameters": str(

                randomized_search.best_params_

            ),

        })

        print(

            f"Best Score : "

            f"{randomized_search.best_score_:.4f}"

        )

        print("\nBest Parameters")

        print(randomized_search.best_params_)

    # -------------------------------------------------------------------------
    # Randomized Search Report
    # -------------------------------------------------------------------------

    randomized_search_report = pd.DataFrame(

        randomized_search_summary

    )

    randomized_search_report = randomized_search_report.sort_values(

        by="Best Score",

        ascending=False,

    )

    save_dataframe(

        randomized_search_report,

        RANDOM_SEARCH_REPORT,

    )

    # -------------------------------------------------------------------------
    # Accuracy Comparison Figure
    # -------------------------------------------------------------------------

    plt.figure(figsize=(10, 6))

    sns.barplot(

        data=randomized_search_report,

        x="Best Score",

        y="Model",

        palette="viridis",

    )

    plt.title("Randomized Search Best Accuracy")

    plt.xlabel("Accuracy")

    plt.ylabel("Model")

    save_figure(

        "randomized_search_accuracy.png",

        HYPERPARAMETER_TUNING_FIGURE_DIRECTORY,

        DPI,

    )

    print("\nRandomized Search Report Saved Successfully.")

    return (

        randomized_models,

        randomized_search_report,

    )

# =============================================================================
# 10. Compare Tuned Models
# =============================================================================

def compare_tuned_models(
    grid_search_report: pd.DataFrame,
    randomized_search_report: pd.DataFrame,
) -> tuple[pd.DataFrame, str]:
    """
    Compare Grid Search and Randomized Search results.
    """

    print_section("Compare Tuned Models")

    comparison_report = grid_search_report.copy()

    comparison_report.rename(
        columns={
            "Best Score": "Grid Search Accuracy"
        },
        inplace=True,
    )

    comparison_report["Randomized Search Accuracy"] = (
        randomized_search_report["Best Score"].values
    )

    comparison_report["Best Accuracy"] = comparison_report[
        [
            "Grid Search Accuracy",
            "Randomized Search Accuracy",
        ]
    ].max(axis=1)

    comparison_report = comparison_report.sort_values(
        by="Best Accuracy",
        ascending=False,
    )

    best_model_name = comparison_report.iloc[0]["Model"]

    save_dataframe(
        comparison_report,
        TUNED_MODEL_COMPARISON_REPORT,
    )

    plt.figure(figsize=(10, 6))

    comparison_plot = comparison_report.melt(
        id_vars="Model",
        value_vars=[
            "Grid Search Accuracy",
            "Randomized Search Accuracy",
        ],
        var_name="Method",
        value_name="Accuracy",
    )

    sns.barplot(
        data=comparison_plot,
        x="Accuracy",
        y="Model",
        hue="Method",
    )

    plt.title("Hyperparameter Tuning Comparison")

    save_figure(
        "tuned_model_comparison.png",
        HYPERPARAMETER_TUNING_FIGURE_DIRECTORY,
        DPI,
    )

    print("\nTuned Model Comparison Completed.")

    return comparison_report, best_model_name


# =============================================================================
# 11. Save Tuned Models
# =============================================================================

def save_tuned_models(
    grid_models: dict,
    best_model_name: str,
) -> None:
    """
    Save tuned machine learning models.
    """

    print_section("Save Tuned Models")

    model_paths = {

        "Decision Tree": TUNED_DECISION_TREE_MODEL_PATH,

        "Random Forest": TUNED_RANDOM_FOREST_MODEL_PATH,

        "Support Vector Machine": TUNED_SVM_MODEL_PATH,

        "Gradient Boosting": TUNED_GRADIENT_BOOSTING_MODEL_PATH,

    }

    for model_name, model in grid_models.items():

        joblib.dump(
            model,
            model_paths[model_name],
        )

        print(f"Saved : {model_name}")

    joblib.dump(
        grid_models[best_model_name],
        BEST_TUNED_MODEL_PATH,
    )

    print("\nBest Tuned Model Saved Successfully.")


# =============================================================================
# 12. Hyperparameter Tuning Summary
# =============================================================================

def hyperparameter_tuning_summary(
    comparison_report: pd.DataFrame,
    best_model_name: str,
) -> None:
    """
    Display summary of hyperparameter tuning.
    """

    print_section("Hyperparameter Tuning Summary")

    print(f"Best Tuned Model : {best_model_name}")

    print("\nModel Comparison\n")

    print(comparison_report)

    print("\nHyperparameter Tuning Completed Successfully.")


# =============================================================================
# 13. Generate Hyperparameter Tuning Report
# =============================================================================

def generate_hyperparameter_report(
    comparison_report: pd.DataFrame,
    best_model_name: str,
) -> None:
    """
    Generate Hyperparameter Tuning Report.
    """

    print_section("Generate Hyperparameter Report")

    report = [

        "# Hyperparameter Tuning Report\n\n",

        "## Best Tuned Model\n\n",

        f"- Model : {best_model_name}\n",

        f"- Accuracy : {comparison_report.iloc[0]['Best Accuracy']:.4f}\n\n",

        "## Generated Reports\n\n",

        "- grid_search_results.csv\n",

        "- randomized_search_results.csv\n",

        "- tuned_model_comparison.csv\n",

        "- best_hyperparameters.csv\n\n",

        "## Saved Models\n\n",

        "- tuned_decision_tree.pkl\n",

        "- tuned_random_forest.pkl\n",

        "- tuned_svm.pkl\n",

        "- tuned_gradient_boosting.pkl\n",

        "- best_tuned_model.pkl\n",

    ]

    report_path = (
        REPORT_DIRECTORY /
        "hyperparameter_tuning_report.md"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:

        file.writelines(report)

    print("\nHyperparameter Tuning Report Generated Successfully.")


# =============================================================================
# 14. Run Complete Hyperparameter Tuning
# =============================================================================

def run_hyperparameter_tuning(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
):
    """
    Execute complete hyperparameter tuning pipeline.
    """

    print("\nStarting Hyperparameter Tuning...\n")

    dataset_overview(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    models = initialize_models()

    parameter_grids = define_hyperparameter_grids()

    grid_models, grid_search_report = perform_grid_search(
        models,
        parameter_grids,
        X_train,
        y_train,
    )

    randomized_models, randomized_search_report = (
        perform_randomized_search(
            models,
            parameter_grids,
            X_train,
            y_train,
        )
    )

    comparison_report, best_model_name = compare_tuned_models(
        grid_search_report,
        randomized_search_report,
    )

    save_tuned_models(
        grid_models,
        best_model_name,
    )

    hyperparameter_tuning_summary(
        comparison_report,
        best_model_name,
    )

    generate_hyperparameter_report(
        comparison_report,
        best_model_name,
    )

    print("\n" + "=" * 80)

    print("HYPERPARAMETER TUNING COMPLETED SUCCESSFULLY")

    print("=" * 80)

    return (
        grid_models,
        randomized_models,
        comparison_report,
        best_model_name,
    )