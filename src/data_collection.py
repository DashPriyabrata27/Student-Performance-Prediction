"""
=============================================================
File Name : data_collection.py
Author    : Ram

Description:
------------
This module is responsible for:

1. Loading the dataset.
2. Verifying the dataset path.
3. Displaying basic dataset information.
4. Returning the DataFrame.

=============================================================
"""

# ============================================================
# Import Libraries
# ============================================================

from pathlib import Path
import pandas as pd


# ============================================================
# Dataset Path
# ============================================================

DATASET_PATH = Path("data/01_raw/student_academic_risk.csv")


# ============================================================
# Load Dataset
# ============================================================

def load_dataset():
    """
    Load the dataset from the CSV file.

    Returns
    -------
    pandas.DataFrame
        Loaded dataset.
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"\nDataset not found!\nExpected Location: {DATASET_PATH}"
        )

    df = pd.read_csv(DATASET_PATH)

    print("=" * 60)
    print("Dataset Loaded Successfully")
    print("=" * 60)

    return df


# ============================================================
# Display Dataset Summary
# ============================================================

def display_dataset_summary(df):
    """
    Display the basic information about the dataset.
    """

    print("\nDataset Summary")
    print("-" * 60)

    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")

    print("\nColumn Names:\n")

    for column in df.columns:
        print(f"• {column}")


# ============================================================
# Display Sample Records
# ============================================================

def display_sample_records(df, rows=5):
    """
    Display sample records.

    Parameters
    ----------
    df : pandas.DataFrame
        Input DataFrame.

    rows : int
        Number of rows to display.
    """

    print("\nSample Records")
    print("-" * 60)

    print(df.head(rows))


# ============================================================
# Run Data Collection Pipeline
# ============================================================

def run_data_collection():
    """
    Complete Data Collection Pipeline.
    """

    df = load_dataset()

    display_dataset_summary(df)

    display_sample_records(df)

    return df