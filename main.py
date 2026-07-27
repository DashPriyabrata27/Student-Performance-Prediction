"""
===============================================================================
File Name   : main.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
Main execution file for the complete Machine Learning pipeline.

Pipeline Flow
-------------
1. Load Dataset
2. Exploratory Data Analysis
3. Data Preprocessing
4. Feature Engineering
5. Train-Test Split
6. Model Building
7. Hyperparameter Tuning
8. Model Evaluation
9. Error Analysis

===============================================================================
"""

# =============================================================================
# 1. Import Libraries
# =============================================================================

import pandas as pd

# =============================================================================
# 2. Import Project Configuration
# =============================================================================

from config.config import RAW_DATA_PATH

# =============================================================================
# 3. Import Project Modules
# =============================================================================

from src.eda import (
    run_eda,
)

from src.data_preprocessing import (
    run_data_preprocessing,
)

from src.feature_engineering import (
    run_feature_engineering,
)

from src.train_test_split import (
    run_train_test_split,
)

from src.model_building import (
    run_model_building,
)

from src.hyperparameter_tuning import (
    run_hyperparameter_tuning,
)

from src.model_evaluation import (
    run_model_evaluation,
)

from src.error_analysis import (
    run_error_analysis,
)

# =============================================================================
# 4. Main Function
# =============================================================================

def main() -> None:
    """
    Execute the complete machine learning pipeline.
    """

    print("\n" + "=" * 80)
    print("STUDENT ACADEMIC RISK PREDICTION USING MACHINE LEARNING")
    print("=" * 80)

    # -------------------------------------------------------------------------
    # Load Dataset
    # -------------------------------------------------------------------------

    print("\nLoading Dataset...\n")

    dataframe = pd.read_csv(

        RAW_DATA_PATH,

    )

    print("Dataset Loaded Successfully.")

    print(f"Dataset Shape : {dataframe.shape}")

    # -------------------------------------------------------------------------
    # Exploratory Data Analysis
    # -------------------------------------------------------------------------

    run_eda(

        dataframe,

    )

    # -------------------------------------------------------------------------
    # Data Preprocessing
    # -------------------------------------------------------------------------

    processed_dataframe = run_data_preprocessing(

        dataframe,

    )

    # -------------------------------------------------------------------------
    # Feature Engineering
    # -------------------------------------------------------------------------

    engineered_dataframe = run_feature_engineering(

        processed_dataframe,

    )

    # -------------------------------------------------------------------------
    # Train Test Split
    # -------------------------------------------------------------------------

    X_train, X_test, y_train, y_test = (

        run_train_test_split(

            engineered_dataframe,

        )

    )

    # -------------------------------------------------------------------------
    # Model Building
    # -------------------------------------------------------------------------

    run_model_building(

        X_train,

        X_test,

        y_train,

        y_test,

    )

    # -------------------------------------------------------------------------
    # Hyperparameter Tuning
    # -------------------------------------------------------------------------

    run_hyperparameter_tuning(

        X_train,

        X_test,

        y_train,

        y_test,

    )

    # -------------------------------------------------------------------------
    # Model Evaluation
    # -------------------------------------------------------------------------

    run_model_evaluation(

        X_train,

        X_test,

        y_train,

        y_test,

    )

    # -------------------------------------------------------------------------
    # Error Analysis
    # -------------------------------------------------------------------------

    run_error_analysis(

        X_test,

        y_test,

    )

    print("\n" + "=" * 80)
    print("PROJECT EXECUTED SUCCESSFULLY")
    print("=" * 80)


# =============================================================================
# 5. Entry Point
# =============================================================================

if __name__ == "__main__":

    main()