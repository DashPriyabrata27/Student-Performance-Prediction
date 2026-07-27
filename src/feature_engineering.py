"""
===============================================================================
File Name   : feature_engineering.py
Project     : Student Academic Risk Prediction using Machine Learning

Description
-----------
This module performs feature engineering on the cleaned dataset
before model training.

The module includes:

1. Feature Overview
2. Feature Creation
3. Feature Transformation
4. Categorical Encoding
5. Numerical Feature Scaling
6. Feature Selection
7. Feature Importance Analysis
8. Multicollinearity Analysis
9. Feature Engineered Dataset Generation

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
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer

from sklearn.ensemble import RandomForestClassifier

from sklearn.feature_selection import (
    SelectKBest,
    VarianceThreshold,
    mutual_info_classif,
)

from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
)

# =============================================================================
# 2. Import Project Configuration
# =============================================================================

from config.config import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET_FEATURE,
    FIGURE_SIZE,
    DPI,
    RANDOM_STATE,
    REPORT_DIRECTORY,
    FEATURE_ENGINEERING_FIGURE_DIRECTORY,
    FEATURE_ENGINEERED_DATA_PATH,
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

FEATURE_ENGINEERING_FIGURE_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

REPORT_DIRECTORY.mkdir(
    parents=True,
    exist_ok=True,
)

FEATURE_ENGINEERED_DATA_PATH.parent.mkdir(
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
# 5. Feature Overview
# =============================================================================

def feature_overview(df: pd.DataFrame) -> None:
    """
    Display information about the available features
    before starting feature engineering.
    """

    print_section("Feature Overview")

    # -------------------------------------------------------------------------
    # Available Numerical Features
    # -------------------------------------------------------------------------

    available_numerical_features = [

        column

        for column in NUMERICAL_FEATURES

        if column in df.columns

    ]

    # -------------------------------------------------------------------------
    # Available Categorical Features
    # -------------------------------------------------------------------------

    available_categorical_features = [

        column

        for column in CATEGORICAL_FEATURES

        if column in df.columns

    ]

    # -------------------------------------------------------------------------
    # Missing Numerical Features
    # -------------------------------------------------------------------------

    missing_numerical_features = [

        column

        for column in NUMERICAL_FEATURES

        if column not in df.columns

    ]

    # -------------------------------------------------------------------------
    # Missing Categorical Features
    # -------------------------------------------------------------------------

    missing_categorical_features = [

        column

        for column in CATEGORICAL_FEATURES

        if column not in df.columns

    ]

    # -------------------------------------------------------------------------
    # Display Information
    # -------------------------------------------------------------------------

    print(f"\nTotal Features : {df.shape[1]}")

    if TARGET_FEATURE not in df.columns:
        raise ValueError(
            f"Target feature '{TARGET_FEATURE}' not found in the dataset."
    )

    print(f"\nTarget Feature : {TARGET_FEATURE}")

    print("\nAvailable Numerical Features\n")

    for index, column in enumerate(
        available_numerical_features,
        start=1,
    ):
        print(f"{index}. {column}")

    print("\nAvailable Categorical Features\n")

    for index, column in enumerate(
        available_categorical_features,
        start=1,
    ):
        print(f"{index}. {column}")

    # -------------------------------------------------------------------------
    # Missing Features
    # -------------------------------------------------------------------------

    if missing_numerical_features:

        print("\nMissing Numerical Features\n")

        for column in missing_numerical_features:

            print(column)

    if missing_categorical_features:

        print("\nMissing Categorical Features\n")

        for column in missing_categorical_features:

            print(column)

    # -------------------------------------------------------------------------
    # Generate Feature Summary Report
    # -------------------------------------------------------------------------

    feature_summary = pd.DataFrame({

        "Feature": available_numerical_features
                   + available_categorical_features,

        "Type":

            ["Numerical"] * len(available_numerical_features)

            +

            ["Categorical"] * len(available_categorical_features)

    })

    save_dataframe(

        feature_summary,

        REPORT_DIRECTORY / "feature_summary.csv",

    )

    print("\nFeature Summary Report Saved Successfully.")

# =============================================================================
# 6. Feature Creation
# =============================================================================

def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create new features from the existing dataset.
    """

    print_section("Feature Creation")

    engineered_features = []

    # -------------------------------------------------------------------------
    # Overall GPA
    # -------------------------------------------------------------------------

    if {"gpa_sem1", "gpa_sem2"}.issubset(df.columns):

        df["overall_gpa"] = (

            df["gpa_sem1"]

            +

            df["gpa_sem2"]

        ) / 2

        engineered_features.append("overall_gpa")

        print("Created : overall_gpa")

    # -------------------------------------------------------------------------
    # Academic Improvement
    # -------------------------------------------------------------------------

    if {"gpa_sem1", "gpa_sem2"}.issubset(df.columns):

        df["academic_improvement"] = (

            df["gpa_sem2"]

            -

            df["gpa_sem1"]

        )

        engineered_features.append("academic_improvement")

        print("Created : academic_improvement")

    # -------------------------------------------------------------------------
    # Academic Performance Index
    # -------------------------------------------------------------------------

    if {

        "attendance",

        "cgpa",

        "activity_score"

    }.issubset(df.columns):

        df["performance_index"] = (

            0.40 * df["attendance"]

            +

            0.40 * df["cgpa"] * 10

            +

            0.20 * df["activity_score"]

        )

        engineered_features.append("performance_index")

        print("Created : performance_index")

    # -------------------------------------------------------------------------
    # Total Academic Experience
    # -------------------------------------------------------------------------

    if {

        "certificates",

        "internships"

    }.issubset(df.columns):

        df["experience_score"] = (

            df["certificates"]

            +

            df["internships"]

        )

        engineered_features.append("experience_score")

        print("Created : experience_score")

    # -------------------------------------------------------------------------
    # Attendance Category
    # -------------------------------------------------------------------------

    if "attendance" in df.columns:

        df["attendance_category"] = pd.cut(

            df["attendance"],

            bins=[0, 60, 75, 90, 100],

            labels=[

                "Poor",

                "Average",

                "Good",

                "Excellent"

            ]

        )

        engineered_features.append("attendance_category")

        print("Created : attendance_category")

    # -------------------------------------------------------------------------
    # Feature Summary
    # -------------------------------------------------------------------------

    feature_report = pd.DataFrame({

        "Created Features": engineered_features

    })

    save_dataframe(

        feature_report,

        REPORT_DIRECTORY /

        "created_features.csv",

    )

    print("\nFeature Creation Completed.")

    return df

# =============================================================================
# 7. Feature Transformation
# =============================================================================

def transform_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply feature transformation techniques to numerical features.
    """

    print_section("Feature Transformation")

    transformed_features = []

    # -------------------------------------------------------------------------
    # Validate Target Feature
    # -------------------------------------------------------------------------

    if TARGET_FEATURE not in df.columns:

        raise ValueError(
            f"Target feature '{TARGET_FEATURE}' not found."
        )

    # -------------------------------------------------------------------------
    # Detect Available Numerical Features
    # -------------------------------------------------------------------------

    numerical_features = [

        column

        for column in df.select_dtypes(
            include=["number"]
        ).columns

        if column != TARGET_FEATURE

    ]

    # -------------------------------------------------------------------------
    # Feature Transformation
    # -------------------------------------------------------------------------

    for column in numerical_features:

        # Skip binary features

        if df[column].nunique() <= 2:

            continue

        # -------------------------------------------------------------
        # Log Transformation
        # -------------------------------------------------------------

        if (df[column] >= 0).all():

            new_column = f"{column}_log"

            df[new_column] = np.log1p(
                df[column]
            )

            transformed_features.append(
                new_column
            )

            print(f"Log Transformation : {column}")

        # -------------------------------------------------------------
        # Square Root Transformation
        # -------------------------------------------------------------

        if (df[column] >= 0).all():

            new_column = f"{column}_sqrt"

            df[new_column] = np.sqrt(
                df[column]
            )

            transformed_features.append(
                new_column
            )

            print(f"Square Root Transformation : {column}")

        # -------------------------------------------------------------
        # Square Transformation
        # -------------------------------------------------------------

        new_column = f"{column}_square"

        df[new_column] = np.square(
            df[column]
        )

        transformed_features.append(
            new_column
        )

        print(f"Square Transformation : {column}")

        # -------------------------------------------------------------
        # Z-Score Transformation
        # -------------------------------------------------------------

        standard_deviation = df[column].std()

        if standard_deviation != 0:

            new_column = f"{column}_zscore"

            df[new_column] = (

                df[column]

                -

                df[column].mean()

            ) / standard_deviation

            transformed_features.append(
                new_column
            )

            print(f"Z-Score Transformation : {column}")

    # -------------------------------------------------------------------------
    # Transformation Report
    # -------------------------------------------------------------------------

    transformation_report = pd.DataFrame({

        "Transformed Feature": transformed_features

    })

    save_dataframe(

        transformation_report,

        REPORT_DIRECTORY /
        "feature_transformation.csv",

    )

    print("\nFeature Transformation Completed Successfully.")

    return df

# =============================================================================
# 8. Encode Categorical Features
# =============================================================================

def encode_categorical_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Encode categorical features using appropriate encoding techniques.
    """

    print_section("Categorical Encoding")

    encoded_features = []

    # -------------------------------------------------------------------------
    # Ordinal Feature Mapping
    # -------------------------------------------------------------------------

    ordinal_mapping = {

        "grade_trend": [

            "declining",

            "stable",

            "improving",

        ]

    }

    # -------------------------------------------------------------------------
    # Encode Features
    # -------------------------------------------------------------------------

    for column in CATEGORICAL_FEATURES:

        # -------------------------------------------------------------
        # Skip Missing Columns
        # -------------------------------------------------------------

        if column not in df.columns:

            print(f"Skipped (Not Found) : {column}")

            continue

        # -------------------------------------------------------------
        # Skip Already Numeric Columns
        # -------------------------------------------------------------

        if pd.api.types.is_numeric_dtype(df[column]):

            print(f"Skipped (Already Numeric) : {column}")

            continue

        # -------------------------------------------------------------
        # Handle Missing Values
        # -------------------------------------------------------------

        df[column] = (

            df[column]

            .fillna("Unknown")

            .astype(str)

            .str.strip()

        )

        # -------------------------------------------------------------
        # Ordinal Encoding
        # -------------------------------------------------------------

        if column in ordinal_mapping:

            expected_categories = ordinal_mapping[column]

            actual_categories = sorted(

                df[column].unique()

            )

            unexpected_categories = [

                category

                for category in actual_categories

                if category not in expected_categories

            ]

            if unexpected_categories:

                print(

                    f"Skipped Ordinal Encoding : {column}"

                )

                print(

                    f"Unexpected Categories : "

                    f"{unexpected_categories}"

                )

                continue

            encoder = OrdinalEncoder(

                categories=[expected_categories]

            )

            df[[column]] = encoder.fit_transform(

                df[[column]]

            )

        # -------------------------------------------------------------
        # Label Encoding
        # -------------------------------------------------------------

        else:

            encoder = LabelEncoder()

            df[column] = encoder.fit_transform(

                df[column]

            )

        encoded_features.append(column)

        print(f"Encoded : {column}")

    # -------------------------------------------------------------------------
    # Encoding Report
    # -------------------------------------------------------------------------

    encoding_report = pd.DataFrame({

        "Encoded Features": encoded_features

    })

    save_dataframe(

        encoding_report,

        REPORT_DIRECTORY /

        "categorical_encoding.csv",

    )

    print(

        "\nCategorical Encoding Completed Successfully."

    )

    return df

# =============================================================================
# 9. Scale Numerical Features
# =============================================================================

def scale_numerical_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Scale numerical features using StandardScaler.
    """

    print_section("Numerical Feature Scaling")

    # -------------------------------------------------------------------------
    # Validate Target Feature
    # -------------------------------------------------------------------------

    if TARGET_FEATURE not in df.columns:

        raise ValueError(

            f"Target feature '{TARGET_FEATURE}' not found."

        )

    # -------------------------------------------------------------------------
    # Detect Numerical Features
    # -------------------------------------------------------------------------

    numerical_features = [

        column

        for column in df.select_dtypes(

            include=["number"]

        ).columns

        if column != TARGET_FEATURE

    ]

    scaled_features = []

    scaler = StandardScaler()

    # -------------------------------------------------------------------------
    # Scale Features
    # -------------------------------------------------------------------------

    for column in numerical_features:

        # -------------------------------------------------------------
        # Skip Binary Features
        # -------------------------------------------------------------

        if df[column].nunique() <= 2:

            print(f"Skipped Binary Feature : {column}")

            continue

        # -------------------------------------------------------------
        # Skip Constant Features
        # -------------------------------------------------------------

        if df[column].std() == 0:

            print(f"Skipped Constant Feature : {column}")

            continue

        df[[column]] = scaler.fit_transform(

            df[[column]]

        )

        scaled_features.append(column)

        print(f"Scaled : {column}")

    # -------------------------------------------------------------------------
    # Scaling Report
    # -------------------------------------------------------------------------

    scaling_report = pd.DataFrame({

        "Scaled Features": scaled_features

    })

    save_dataframe(

        scaling_report,

        REPORT_DIRECTORY /

        "feature_scaling.csv",

    )

    print(

        "\nNumerical Feature Scaling Completed Successfully."

    )

    return df


# =============================================================================
# 10. Feature Selection
# =============================================================================

def feature_selection(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform feature selection using Variance Threshold
    and Mutual Information.
    """

    print_section("Feature Selection")

    # -------------------------------------------------------------------------
    # Validate Target Feature
    # -------------------------------------------------------------------------

    if TARGET_FEATURE not in df.columns:

        raise ValueError(
            f"Target feature '{TARGET_FEATURE}' not found."
        )

    # -------------------------------------------------------------------------
    # Separate Features and Target
    # -------------------------------------------------------------------------

    X = df.drop(columns=[TARGET_FEATURE])

    y = df[TARGET_FEATURE]

    # -------------------------------------------------------------------------
    # Select Numerical Features Only
    # -------------------------------------------------------------------------

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns

    X_numeric = X[numerical_columns]

    # -------------------------------------------------------------------------
    # Variance Threshold
    # -------------------------------------------------------------------------

    variance_selector = VarianceThreshold(
        threshold=0.01
    )

    variance_selector.fit(X_numeric)

    selected_columns = X_numeric.columns[
        variance_selector.get_support()
    ]

    X_selected = X_numeric[selected_columns]

    print("\nVariance Threshold Applied Successfully.")

    # -------------------------------------------------------------------------
    # Mutual Information
    # -------------------------------------------------------------------------

    mutual_scores = mutual_info_classif(

        X_selected,

        y,

        random_state=RANDOM_STATE

    )

    mutual_information = pd.DataFrame({

        "Feature": X_selected.columns,

        "Mutual Information": mutual_scores

    })

    mutual_information = mutual_information.sort_values(

        by="Mutual Information",

        ascending=False

    )

    print("\nTop Features")

    print(mutual_information.head(10))

    # -------------------------------------------------------------------------
    # SelectKBest
    # -------------------------------------------------------------------------

    k = min(10, X_selected.shape[1])

    selector = SelectKBest(

        score_func=mutual_info_classif,

        k=k

    )

    selector.fit(

        X_selected,

        y

    )

    selected_features = X_selected.columns[
        selector.get_support()
    ]

    print("\nSelected Features")

    for feature in selected_features:

        print(feature)

    # -------------------------------------------------------------------------
    # Create Final Dataset
    # -------------------------------------------------------------------------

    final_dataset = X_selected[selected_features].copy()

    final_dataset[TARGET_FEATURE] = y

    # -------------------------------------------------------------------------
    # Save Feature Selection Report
    # -------------------------------------------------------------------------

    feature_selection_report = pd.DataFrame({

        "Selected Feature": selected_features

    })

    save_dataframe(

        feature_selection_report,

        REPORT_DIRECTORY /

        "feature_selection.csv",

    )

    save_dataframe(

        mutual_information,

        REPORT_DIRECTORY /

        "mutual_information.csv",

    )

    print("\nFeature Selection Completed.")

    return final_dataset


# =============================================================================
# 11. Feature Importance Analysis
# =============================================================================

def feature_importance_analysis(df: pd.DataFrame) -> None:
    """
    Analyze feature importance using Random Forest.
    """

    print_section("Feature Importance Analysis")

    # -------------------------------------------------------------------------
    # Validate Target Feature
    # -------------------------------------------------------------------------

    if TARGET_FEATURE not in df.columns:

        raise ValueError(
            f"Target feature '{TARGET_FEATURE}' not found."
        )

    # -------------------------------------------------------------------------
    # Separate Features and Target
    # -------------------------------------------------------------------------

    X = df.drop(columns=[TARGET_FEATURE])

    y = df[TARGET_FEATURE]

    # -------------------------------------------------------------------------
    # Select Numerical Features
    # -------------------------------------------------------------------------

    X = X.select_dtypes(include=["number"])

    # -------------------------------------------------------------------------
    # Train Random Forest
    # -------------------------------------------------------------------------

    model = RandomForestClassifier(

        n_estimators=200,

        random_state=RANDOM_STATE,

        n_jobs=-1

    )

    model.fit(X, y)

    # -------------------------------------------------------------------------
    # Feature Importance
    # -------------------------------------------------------------------------

    feature_importance = pd.DataFrame({

        "Feature": X.columns,

        "Importance": model.feature_importances_

    })

    feature_importance = feature_importance.sort_values(

        by="Importance",

        ascending=False

    )

    print("\nTop 10 Important Features\n")

    print(feature_importance.head(10))

    # -------------------------------------------------------------------------
    # Save Report
    # -------------------------------------------------------------------------

    save_dataframe(

        feature_importance,

        REPORT_DIRECTORY /

        "feature_importance.csv",

    )

    # -------------------------------------------------------------------------
    # Feature Importance Plot
    # -------------------------------------------------------------------------

    plt.figure(figsize=(12, 8))

    sns.barplot(

        data=feature_importance.head(15),

        x="Importance",

        y="Feature",

        palette="viridis"

    )

    plt.title("Top 15 Feature Importance")

    plt.xlabel("Importance Score")

    plt.ylabel("Feature")

    save_figure(

        "feature_importance.png",

        FEATURE_ENGINEERING_FIGURE_DIRECTORY,

        DPI,

    )

    print("\nFeature Importance Figure Saved.")

    print("\nFeature Importance Analysis Completed.")


# =============================================================================
# 12. Multicollinearity Analysis
# =============================================================================

from statsmodels.stats.outliers_influence import variance_inflation_factor


def multicollinearity_analysis(df: pd.DataFrame) -> None:
    """
    Analyze multicollinearity among numerical features
    using Correlation Matrix and Variance Inflation Factor (VIF).
    """

    print_section("Multicollinearity Analysis")

    # -------------------------------------------------------------------------
    # Validate Target Feature
    # -------------------------------------------------------------------------

    if TARGET_FEATURE not in df.columns:

        raise ValueError(
            f"Target feature '{TARGET_FEATURE}' not found."
        )

    # -------------------------------------------------------------------------
    # Select Numerical Features
    # -------------------------------------------------------------------------

    numerical_df = df.select_dtypes(
        include=["number"]
    ).copy()

    if TARGET_FEATURE in numerical_df.columns:

        numerical_df.drop(
            columns=[TARGET_FEATURE],
            inplace=True,
        )

    # -------------------------------------------------------------------------
    # Correlation Matrix
    # -------------------------------------------------------------------------

    correlation_matrix = numerical_df.corr()

    save_dataframe(

        correlation_matrix,

        REPORT_DIRECTORY /
        "correlation_matrix.csv",

    )

    print("\nCorrelation Matrix Saved.")

    # -------------------------------------------------------------------------
    # Correlation Heatmap
    # -------------------------------------------------------------------------

    plt.figure(figsize=(12,10))

    sns.heatmap(

        correlation_matrix,

        annot=True,

        cmap="coolwarm",

        fmt=".2f",

        linewidths=0.5

    )

    plt.title("Correlation Heatmap")

    save_figure(

        "correlation_heatmap.png",

        FEATURE_ENGINEERING_FIGURE_DIRECTORY,

        DPI,

    )

    print("Correlation Heatmap Saved.")

    # -------------------------------------------------------------------------
    # Variance Inflation Factor (VIF)
    # -------------------------------------------------------------------------

    vif_report = pd.DataFrame()

    vif_report["Feature"] = numerical_df.columns

    vif_report["VIF"] = [

        variance_inflation_factor(

            numerical_df.values,

            index

        )

        for index in range(

            numerical_df.shape[1]

        )

    ]

    vif_report = vif_report.sort_values(

        by="VIF",

        ascending=False

    )

    save_dataframe(

        vif_report,

        REPORT_DIRECTORY /

        "vif_report.csv",

    )

    print("\nVariance Inflation Factor Report Saved.")

    print("\nTop Multicollinear Features\n")

    print(vif_report.head(10))

    print("\nMulticollinearity Analysis Completed.")

# =============================================================================
# 13. Save Feature Engineered Dataset
# =============================================================================

def save_feature_engineered_dataset(
    df: pd.DataFrame,
) -> None:
    """
    Save the feature engineered dataset.
    """

    print_section("Save Feature Engineered Dataset")

    save_dataframe(

        df,

        FEATURE_ENGINEERED_DATA_PATH,

    )

    print(

        f"\nFeature Engineered Dataset Saved : "

        f"{FEATURE_ENGINEERED_DATA_PATH}"

    )


# =============================================================================
# 14. Feature Engineering Summary
# =============================================================================

def feature_engineering_summary(
    df: pd.DataFrame,
) -> None:
    """
    Display summary of feature engineering.
    """

    print_section("Feature Engineering Summary")

    print(f"Total Rows      : {df.shape[0]}")

    print(f"Total Columns   : {df.shape[1]}")

    print(

        f"\nNumerical Features : "

        f"{len(df.select_dtypes(include=['number']).columns)}"

    )

    print(

        f"Categorical Features : "

        f"{len(df.select_dtypes(exclude=['number']).columns)}"

    )

    print(

        f"\nMissing Values : "

        f"{df.isnull().sum().sum()}"

    )

    print(

        f"Duplicate Rows : "

        f"{df.duplicated().sum()}"

    )

    print("\nFeature Engineering Completed Successfully.")


# =============================================================================
# 15. Generate Feature Engineering Report
# =============================================================================

def generate_feature_engineering_report() -> None:
    """
    Generate feature engineering report.
    """

    print_section("Generate Feature Engineering Report")

    report = [

        "# Feature Engineering Report\n\n",

        "## Generated Reports\n\n",

        "- feature_summary.csv\n",

        "- created_features.csv\n",

        "- feature_transformation.csv\n",

        "- encoding_report.csv\n",

        "- feature_scaling.csv\n",

        "- feature_selection.csv\n",

        "- mutual_information.csv\n",

        "- feature_importance.csv\n",

        "- correlation_matrix.csv\n",

        "- vif_report.csv\n\n",

        "## Generated Dataset\n\n",

        "- feature_engineered_data.csv\n\n",

        "The dataset has been successfully prepared "

        "for Train-Test Split and Model Building.\n"

    ]

    with open(

        REPORT_DIRECTORY /

        "feature_engineering_report.md",

        "w",

        encoding="utf-8",

    ) as file:

        file.writelines(report)

    print(

        "\nFeature Engineering Report Generated Successfully."

    )


# =============================================================================
# 16. Run Complete Feature Engineering
# =============================================================================

def run_feature_engineering(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Execute complete feature engineering pipeline.
    """

    print("\nStarting Feature Engineering...\n")

    feature_overview(df)

    df = create_features(df)

    df = transform_features(df)

    df = encode_categorical_features(df)

    df = scale_numerical_features(df)

    df = feature_selection(df)

    feature_importance_analysis(df)

    multicollinearity_analysis(df)

    feature_engineering_summary(df)

    save_feature_engineered_dataset(df)

    generate_feature_engineering_report()

    print("\n" + "=" * 80)

    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY")

    print("=" * 80)

    return df

