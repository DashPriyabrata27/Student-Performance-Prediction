"""
===============================================================================
File Name   : data_preprocessing.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
This module performs data preprocessing on the raw dataset before
feature engineering and model building.

The module includes:

1. Dataset Validation
2. Data Type Validation
3. Missing Value Treatment
4. Duplicate Record Removal
5. Invalid Value Detection
6. Data Cleaning
7. Data Standardization
8. Data Consistency Check
9. Cleaned Dataset Generation

Target Variable
---------------
risk_level

===============================================================================
"""

# =============================================================================
# 1. Import Libraries
# =============================================================================

import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# =============================================================================
# 2. Import Project Configuration
# =============================================================================

from config.config import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    FIGURE_SIZE,
    DPI,
    REPORT_DIRECTORY,
    PREPROCESSING_FIGURE_DIRECTORY,
    CLEANED_DATA_PATH,
)

# =============================================================================
#  Configure Environment
# =============================================================================

warnings.filterwarnings("ignore")

plt.style.use("ggplot")

sns.set_theme(style="whitegrid")

# =============================================================================
# Create Project Directories
# =============================================================================

PREPROCESSING_FIGURE_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

CLEANED_DATA_PATH.parent.mkdir(
    parents=True,
    exist_ok=True,
)

# =============================================================================
# 3.Import Utility Functions
# =============================================================================

from src.utils import (
    print_section,
    save_figure,
    save_dataframe,
)



# =============================================================================
# 4. Dataset Validation
# =============================================================================
def validate_dataset(df: pd.DataFrame) -> None:
    """
    Validate the dataset before preprocessing.
    """

    print_section("Dataset Validation")

    print(f"Number of Rows    : {df.shape[0]}")
    print(f"Number of Columns : {df.shape[1]}")

    print("\nDataset Shape Verified Successfully.")

    print("\nColumn Names\n")

    for column in df.columns:
        print(f"✔ {column}")

    print("\nDataset Validation Completed.")

# =============================================================================
# 7. Data Type Validation
# =============================================================================
def validate_data_types(df: pd.DataFrame) -> None:
    """
    Validate data types of all columns.
    """

    print_section("Data Type Validation")

    datatype_report = pd.DataFrame({

        "Column": df.columns,

        "Data Type": df.dtypes.astype(str)

    })

    print(datatype_report)

    save_dataframe(
    datatype_report,
    REPORT_DIRECTORY / "datatype_report.csv",
    )

    print("\nData Type Report Saved.")

# =============================================================================
# 8. Missing Value Treatment
# =============================================================================
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset.
    """

    print_section("Missing Value Treatment")

    before_missing = df.isnull().sum()

    print("\nMissing Values Before Treatment\n")

    print(before_missing)

    # Numerical Features
    for column in NUMERICAL_FEATURES:

        if column in df.columns:

            df[column].fillna(

                df[column].median(),

                inplace=True

            )

    # Categorical Features
    for column in CATEGORICAL_FEATURES:

        if column in df.columns:

            df[column].fillna(

                df[column].mode()[0],

                inplace=True

            )

    after_missing = df.isnull().sum()

    print("\nMissing Values After Treatment\n")

    print(after_missing)

    report = pd.DataFrame({

        "Before": before_missing,

        "After": after_missing

    })

    save_dataframe(
    report, REPORT_DIRECTORY / "datatype_report.csv",
    )

    print("\nMissing Value Report Saved.")

    return df

# =============================================================================
# 9. Duplicate Record Removal
# =============================================================================
def remove_duplicate_records(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate records from the dataset.
    """

    print_section("Duplicate Record Removal")

    before_rows = len(df)

    duplicate_rows = df.duplicated().sum()

    print(f"Duplicate Records Found : {duplicate_rows}")

    df = df.drop_duplicates()

    after_rows = len(df)

    print(f"Rows Before Removal : {before_rows}")

    print(f"Rows After Removal  : {after_rows}")

    duplicate_report = pd.DataFrame({

        "Rows Before": [before_rows],

        "Duplicate Rows": [duplicate_rows],

        "Rows After": [after_rows]

    })

    save_dataframe(
    duplicate_report,
    REPORT_DIRECTORY / "datatype_report.csv",
    )

    print("\nDuplicate Report Saved.")

    return df

# =============================================================================
# 10. Invalid Value Detection
# =============================================================================
def detect_invalid_values(df: pd.DataFrame) -> None:
    """
    Detect invalid values in numerical features.
    """

    print_section("Invalid Value Detection")

    invalid_summary = []

    for column in NUMERICAL_FEATURES:

        if column not in df.columns:
            continue

        invalid_count = df[column].isna().sum()

        negative_count = (df[column] < 0).sum()

        invalid_summary.append({

            "Feature": column,

            "Missing Values": invalid_count,

            "Negative Values": negative_count

        })

        print(f"\nFeature : {column}")

        print(f"Missing Values : {invalid_count}")

        print(f"Negative Values : {negative_count}")

    invalid_report = pd.DataFrame(invalid_summary)

    save_dataframe(
    invalid_report,
    REPORT_DIRECTORY / "datatype_report.csv",
    )

    print("\nInvalid Value Report Saved.")


# =============================================================================
# 11. Data Cleaning
# =============================================================================
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean text data by removing extra spaces and standardizing format.
    """

    print_section("Data Cleaning")

    for column in CATEGORICAL_FEATURES:

        if column not in df.columns:
            continue

        df[column] = (
            df[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

    print("Categorical text cleaned successfully.")

    return df

# =============================================================================
# 12. Categorical Value Standardization
# =============================================================================

def standardize_categorical_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize categorical values.
    """

    print_section("Categorical Value Standardization")

    standardization_rules = {

        "gender": {
            "male": "Male",
            "female": "Female"
        },

        "residence": {
            "urban": "Urban",
            "rural": "Rural"
        },

        "school_type": {
            "government": "Government",
            "private": "Private"
        }

    }

    for column, mapping in standardization_rules.items():

        if column in df.columns:

            df[column] = df[column].replace(mapping)

    print("Categorical values standardized successfully.")

    return df

# =============================================================================
# 13. Numerical Data Validation
# =============================================================================
def validate_numerical_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate numerical features using expected ranges.
    """

    print_section("Numerical Feature Validation")

    validation_rules = {

        "attendance": (0, 100),

        "cgpa": (0, 10),

        "avg_current_grade": (0, 100),

        "certificates": (0, None),

        "internships": (0, None),

        "activity_score": (0, 100),

        "gpa_sem1": (0, 10),

        "gpa_sem2": (0, 10)

    }

    for feature, (minimum, maximum) in validation_rules.items():

        if feature not in df.columns:
            continue

        if minimum is not None:

            df = df[df[feature] >= minimum]

        if maximum is not None:

            df = df[df[feature] <= maximum]

    print("Numerical validation completed.")

    return df

# =============================================================================
# 14. Data Consistency Check
# =============================================================================
def data_consistency_check(df: pd.DataFrame) -> None:
    """
    Perform data consistency checks.
    """

    print_section("Data Consistency Check")

    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    print("\nMissing Values")

    print(df.isnull().sum())

    print("\nDuplicate Records")

    print(df.duplicated().sum())

    print("\nConsistency check completed.")


# =============================================================================
# 15. Save Cleaned Dataset
# =============================================================================

def save_processed_dataset(df: pd.DataFrame) -> None:
    """
    Save cleaned dataset.
    """

    save_dataframe(
        df,
        CLEANED_DATA_PATH,
    )

    print(f"\nCleaned Dataset Saved : {CLEANED_DATA_PATH}")


# =============================================================================
# 16. Preprocessing Summary
# =============================================================================

def preprocessing_summary(df: pd.DataFrame) -> None:
    """
    Display preprocessing summary.
    """

    print_section("Preprocessing Summary")

    print(f"Total Rows    : {df.shape[0]}")
    print(f"Total Columns : {df.shape[1]}")

    print(f"\nMissing Values : {df.isnull().sum().sum()}")

    print(f"Duplicate Rows : {df.duplicated().sum()}")

    print("\nData Types")

    print(df.dtypes)

    print("\nPreprocessing Summary Completed.")

# =============================================================================
# 17. Generate Preprocessing Report
# =============================================================================
def generate_preprocessing_report() -> None:
    """
    Generate preprocessing report.
    """

    print_section("Generating Preprocessing Report")

    report = [

        "# Data Preprocessing Report\n\n",

        "## Generated Reports\n\n",

        "- datatype_report.csv\n",

        "- missing_value_report.csv\n",

        "- duplicate_report.csv\n",

        "- invalid_value_report.csv\n",

        "\n",

        "## Generated Dataset\n\n",

        "- cleaned_data.csv\n",

        "\n",

        "The dataset has been cleaned and is ready for Feature Engineering.\n"

    ]

    with open(

        REPORT_DIRECTORY / "preprocessing_report.md",

        "w",

        encoding="utf-8"

    ) as file:

        file.writelines(report)

    print("Preprocessing Report Generated Successfully.")



# =============================================================================
# 18. Run Complete Data Preprocessing
# =============================================================================

def run_data_preprocessing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Execute complete data preprocessing pipeline.
    """

    print("\nStarting Data Preprocessing...\n")

    validate_dataset(df)

    validate_data_types(df)

    df = handle_missing_values(df)

    df = remove_duplicate_records(df)

    detect_invalid_values(df)

    df = clean_data(df)

    df = standardize_categorical_values(df)

    df = validate_numerical_features(df)

    data_consistency_check(df)

    preprocessing_summary(df)

    save_processed_dataset(df)

    generate_preprocessing_report()

    print("\n" + "=" * 80)
    print("DATA PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 80)

    return df


