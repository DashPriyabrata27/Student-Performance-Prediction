"""
===============================================================================
File Name   : train_test_split.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
This module splits the feature engineered dataset into
training and testing datasets.

The module includes:

1. Dataset Overview
2. Target Validation
3. Feature and Target Separation
4. Train-Test Split
5. Save Training Dataset
6. Save Testing Dataset
7. Generate Train-Test Report

Target Variable
---------------
risk_level

===============================================================================
"""

# =============================================================================
# 1. Import Libraries
# =============================================================================

import warnings

import pandas as pd

from sklearn.model_selection import train_test_split

# =============================================================================
# 2. Import Project Configuration
# =============================================================================

from config.config import (
    TARGET_FEATURE,
    RANDOM_STATE,
    TEST_SIZE,
    REPORT_DIRECTORY,
    TRAIN_DATA_DIRECTORY,
    TEST_DATA_DIRECTORY,
)

# =============================================================================
# 3. Configure Environment
# =============================================================================

warnings.filterwarnings("ignore")

REPORT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

TRAIN_DATA_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

TEST_DATA_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

# =============================================================================
# 4. Import Utility Functions
# =============================================================================

from src.utils import (
    print_section,
    save_dataframe,
)


# =============================================================================
# 5. Dataset Overview
# =============================================================================

def dataset_overview(df: pd.DataFrame) -> None:
    """
    Display basic information about the feature engineered dataset.
    """

    print_section("Dataset Overview")

    print(f"Total Rows    : {df.shape[0]}")

    print(f"Total Columns : {df.shape[1]}")

    print("\nColumn Names\n")

    for index, column in enumerate(df.columns, start=1):

        print(f"{index}. {column}")

    print("\nData Types\n")

    print(df.dtypes.to_string())

    print("\nFirst Five Records\n")

    print(df.head())

    print("\nLast Five Records\n")

    print(df.tail())


# =============================================================================
# 6. Validate Target Feature
# =============================================================================

def validate_target_feature(
    df: pd.DataFrame,
) -> None:
    """
    Validate whether the target feature exists.
    """

    print_section("Target Feature Validation")

    if TARGET_FEATURE not in df.columns:

        raise ValueError(

            f"Target Feature '{TARGET_FEATURE}' "

            "not found in dataset."

        )

    print(

        f"\nTarget Feature Found : "

        f"{TARGET_FEATURE}"

    )


# =============================================================================
# 7. Separate Features and Target
# =============================================================================

def separate_features_target(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate independent features and target variable.
    """

    print_section("Feature Target Separation")

    X = df.drop(
        columns=[TARGET_FEATURE]
    )

    y = df[TARGET_FEATURE]

    print(f"\nFeature Matrix Shape : {X.shape}")

    print(f"Target Vector Shape  : {y.shape}")

    print("\nFeature Columns\n")

    for index, column in enumerate(
        X.columns,
        start=1,
    ):

        print(f"{index}. {column}")

    return X, y

# =============================================================================
# 8. Perform Train-Test Split
# =============================================================================

def perform_train_test_split(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """
    Split the dataset into training and testing datasets.
    """

    print_section("Train Test Split")

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=TEST_SIZE,

        random_state=RANDOM_STATE,

        stratify=y,

        shuffle=True,

    )

    print(f"\nTraining Samples : {len(X_train)}")

    print(f"Testing Samples  : {len(X_test)}")

    print("\nTrain-Test Split Completed Successfully.")

    return (

        X_train,

        X_test,

        y_train,

        y_test,

    )


# =============================================================================
# 9. Save Training Dataset
# =============================================================================

def save_training_dataset(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> None:
    """
    Save the training dataset.
    """

    print_section("Save Training Dataset")

    save_dataframe(

        X_train,

        TRAIN_DATA_DIRECTORY /
        "X_train.csv",

    )

    save_dataframe(

        y_train.to_frame(

            name=TARGET_FEATURE

        ),

        TRAIN_DATA_DIRECTORY /
        "y_train.csv",

    )

    print("\nTraining Dataset Saved Successfully.")


# =============================================================================
# 10. Save Testing Dataset
# =============================================================================

def save_testing_dataset(
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> None:
    """
    Save the testing dataset.
    """

    print_section("Save Testing Dataset")

    save_dataframe(

        X_test,

        TEST_DATA_DIRECTORY /
        "X_test.csv",

    )

    save_dataframe(

        y_test.to_frame(

            name=TARGET_FEATURE

        ),

        TEST_DATA_DIRECTORY /
        "y_test.csv",

    )

    print("\nTesting Dataset Saved Successfully.")


# =============================================================================
# 11. Train-Test Split Summary
# =============================================================================

def train_test_split_summary(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """
    Display summary of the train-test split.
    """

    print_section("Train-Test Split Summary")

    print(f"Training Samples      : {len(X_train)}")

    print(f"Testing Samples       : {len(X_test)}")

    print(f"\nX_train Shape         : {X_train.shape}")

    print(f"X_test Shape          : {X_test.shape}")

    print(f"y_train Shape         : {y_train.shape}")

    print(f"y_test Shape          : {y_test.shape}")

    print("\nTraining Target Distribution\n")

    print(y_train.value_counts())

    print("\nTesting Target Distribution\n")

    print(y_test.value_counts())

    print("\nTrain-Test Split Completed Successfully.")


# =============================================================================
# 12. Generate Train-Test Split Report
# =============================================================================

def generate_train_test_split_report(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """
    Generate train-test split report.
    """

    print_section("Generate Train-Test Split Report")

    report = [

        "# Train-Test Split Report\n\n",

        "## Dataset Summary\n\n",

        f"- Training Samples : {len(X_train)}\n",

        f"- Testing Samples : {len(X_test)}\n\n",

        "## Dataset Shape\n\n",

        f"- X_train : {X_train.shape}\n",

        f"- X_test : {X_test.shape}\n",

        f"- y_train : {y_train.shape}\n",

        f"- y_test : {y_test.shape}\n\n",

        "## Generated Files\n\n",

        "- X_train.csv\n",

        "- y_train.csv\n",

        "- X_test.csv\n",

        "- y_test.csv\n",

    ]

    report_path = (

        REPORT_DIRECTORY /

        "train_test_split_report.md"

    )

    with open(

        report_path,

        "w",

        encoding="utf-8",

    ) as file:

        file.writelines(report)

    print("\nTrain-Test Split Report Generated Successfully.")


# =============================================================================
# 13. Run Complete Train-Test Split
# =============================================================================

def run_train_test_split(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
]:
    """
    Execute complete train-test split pipeline.
    """

    print("\nStarting Train-Test Split...\n")

    dataset_overview(df)

    validate_target_feature(df)

    X, y = separate_features_target(df)

    X_train, X_test, y_train, y_test = perform_train_test_split(
        X,
        y,
    )

    save_training_dataset(
        X_train,
        y_train,
    )

    save_testing_dataset(
        X_test,
        y_test,
    )

    train_test_split_summary(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    generate_train_test_split_report(
        X_train,
        X_test,
        y_train,
        y_test,
    )

    print("\n" + "=" * 80)

    print("TRAIN-TEST SPLIT COMPLETED SUCCESSFULLY")

    print("=" * 80)

    return (

        X_train,

        X_test,

        y_train,

        y_test,

    )


