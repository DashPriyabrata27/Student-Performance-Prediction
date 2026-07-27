"""
==============================================================
File Name : data_understanding.py
Author    : Ram

Description:
------------
This module performs Data Understanding by analyzing
the dataset without modifying it.
==============================================================
"""

# ==========================================================
# Import Libraries
# ==========================================================

import pandas as pd


# ==========================================================
# Dataset Shape
# ==========================================================

def dataset_shape(df):
    """Display dataset shape."""

    print("\n" + "=" * 60)
    print("DATASET SHAPE")
    print("=" * 60)

    print(f"Rows    : {df.shape[0]}")
    print(f"Columns : {df.shape[1]}")


# ==========================================================
# Column Names
# ==========================================================

def column_names(df):
    """Display all column names."""

    print("\n" + "=" * 60)
    print("COLUMN NAMES")
    print("=" * 60)

    for i, column in enumerate(df.columns, start=1):
        print(f"{i}. {column}")


# ==========================================================
# Data Types
# ==========================================================

def data_types(df):
    """Display data types."""

    print("\n" + "=" * 60)
    print("DATA TYPES")
    print("=" * 60)

    print(df.dtypes)


# ==========================================================
# Missing Values
# ==========================================================

def missing_values(df):
    """Display missing values."""

    print("\n" + "=" * 60)
    print("MISSING VALUES")
    print("=" * 60)

    missing = df.isnull().sum()

    print(missing)


# ==========================================================
# Duplicate Records
# ==========================================================

def duplicate_records(df):
    """Display duplicate count."""

    print("\n" + "=" * 60)
    print("DUPLICATE RECORDS")
    print("=" * 60)

    print(f"Duplicate Rows : {df.duplicated().sum()}")


# ==========================================================
# Dataset Information
# ==========================================================

def dataset_information(df):
    """Display dataset information."""

    print("\n" + "=" * 60)
    print("DATASET INFORMATION")
    print("=" * 60)

    df.info()


# ==========================================================
# Statistical Summary
# ==========================================================

def statistical_summary(df):
    """Display statistical summary."""

    print("\n" + "=" * 60)
    print("STATISTICAL SUMMARY")
    print("=" * 60)

    print(df.describe(include="all"))


# ==========================================================
# Numerical Features
# ==========================================================

def numerical_features(df):
    """Display numerical features."""

    print("\n" + "=" * 60)
    print("NUMERICAL FEATURES")
    print("=" * 60)

    numerical = df.select_dtypes(include=["int64", "float64"]).columns

    print(list(numerical))


# ==========================================================
# Categorical Features
# ==========================================================

def categorical_features(df):
    """Display categorical features."""

    print("\n" + "=" * 60)
    print("CATEGORICAL FEATURES")
    print("=" * 60)

    categorical = df.select_dtypes(include=["object", "category"]).columns

    print(list(categorical))


# ==========================================================
# Target Variable
# ==========================================================

def target_variable():
    """Display target variable."""

    print("\n" + "=" * 60)
    print("TARGET VARIABLE")
    print("=" * 60)

    print("Target Column : risk_level")


# ==========================================================
# Run Complete Data Understanding
# ==========================================================

def run_data_understanding(df):
    """Execute all Data Understanding steps."""

    dataset_shape(df)

    column_names(df)

    data_types(df)

    dataset_information(df)

    statistical_summary(df)

    missing_values(df)

    duplicate_records(df)

    numerical_features(df)

    categorical_features(df)

    target_variable()