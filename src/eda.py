"""
Module Documentation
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
    TARGET_FEATURE,
    FIGURE_SIZE,
    DPI,
    RANDOM_STATE,
    REPORT_DIRECTORY,
    EDA_FIGURE_DIRECTORY,

)

# =============================================================================
# 3. Configure Environment
# =============================================================================

warnings.filterwarnings("ignore")

plt.style.use("ggplot")

sns.set_theme(style="whitegrid")

EDA_FIGURE_DIRECTORY.mkdir(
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
    save_figure,
    save_dataframe,
)

# =============================================================================
# 5. Dataset Overview
# =============================================================================

def dataset_overview(df: pd.DataFrame) -> None:
    """
    Display the overall information of the dataset.
    """

    print_section("Dataset Overview")

    print(f"Number of Rows    : {df.shape[0]}")
    print(f"Number of Columns : {df.shape[1]}")

    print("\nColumn Names\n")

    for index, column in enumerate(df.columns, start=1):
        print(f"{index}. {column}")

    print("\nData Types\n")

    print(df.dtypes.to_string())

    print("\nDataset Information\n")

    df.info(memory_usage="deep")

    print("\nFirst Five Records\n")

    print(df.head())

    print("\nLast Five Records\n")

    print(df.tail())


    print("\nNumerical Summary")

    print("-" * 60)

    print(df.describe())

    print("\nCategorical Summary")

    print("-" * 60)

    print(df.describe(include="object"))


# =============================================================================
# 6. Missing Value Analysis
# =============================================================================

def missing_value_analysis(df: pd.DataFrame) -> None:
    """
    Analyze missing values.
    """

    print_section("Missing Value Analysis")

    missing_values = df.isnull().sum()

    missing_percentage = (

        df.isnull().sum()

        / len(df)

        * 100

    ).round(2)

    report = pd.DataFrame({

        "Missing Values": missing_values,

        "Percentage": missing_percentage

    })

    print(report)

    save_dataframe(
    report,
    REPORT_DIRECTORY /"missing_values.csv",
    )

    print("\nMissing Value Report Saved.")


# =============================================================================
# 7. Duplicate Record Analysis
# =============================================================================

def duplicate_record_analysis(df: pd.DataFrame) -> None:
    """
    Analyze duplicate records.
    """

    print_section("Duplicate Record Analysis")

    duplicate_rows = df.duplicated().sum()

    print(f"Total Records     : {len(df)}")

    print(f"Duplicate Records : {duplicate_rows}")

    duplicate_report = pd.DataFrame({

        "Duplicate Records": [duplicate_rows]

    })

    save_dataframe(
    duplicate_report,
    REPORT_DIRECTORY /"duplicate_records.csv",
    )

    print("\nDuplicate Report Saved.")


# =============================================================================
# 8. Numerical Statistics
# =============================================================================

def numerical_statistics(df: pd.DataFrame) -> None:
    """
    Generate descriptive statistics for numerical features.
    """

    print_section("Numerical Feature Statistics")

    statistics = []

    for column in NUMERICAL_FEATURES:

        if column not in df.columns:
            continue

        print(f"\nFeature : {column}")

        print("-" * 60)

        summary = {

            "Feature": column,

            "Mean": df[column].mean(),

            "Median": df[column].median(),

            "Mode": df[column].mode()[0],

            "Minimum": df[column].min(),

            "Maximum": df[column].max(),

            "Range": df[column].max() - df[column].min(),

            "Variance": df[column].var(),

            "Standard Deviation": df[column].std(),

            "Q1": df[column].quantile(0.25),

            "Q2": df[column].quantile(0.50),

            "Q3": df[column].quantile(0.75),

            "IQR": (
                df[column].quantile(0.75)
                -
                df[column].quantile(0.25)
            ),

            "Skewness": df[column].skew(),

            "Kurtosis": df[column].kurt(),

        }

        for key, value in summary.items():

            print(f"{key:<22}: {value}")

        statistics.append(summary)

    statistics_df = pd.DataFrame(statistics)

    save_dataframe(
    statistics_df,
    REPORT_DIRECTORY /
    "descriptive_statistics.csv",
    )

    print("\nDescriptive Statistics Saved.")


# =============================================================================
# 9. Histogram
# =============================================================================

def plot_histogram(df: pd.DataFrame) -> None:
    """
    Plot histograms for all numerical features.
    """

    print_section("Histogram")

    for column in NUMERICAL_FEATURES:
        if column not in df.columns:
                    continue

        plt.figure(figsize=FIGURE_SIZE)

        sns.histplot(
            data=df,
            x=column,
            bins=30,
            kde=True,
            color="steelblue",
            edgecolor="black"
        )

        plt.title(f"Histogram of {column}")

        plt.xlabel(column)

        plt.ylabel("Frequency")

        save_figure(f"{column}_histogram.png",EDA_FIGURE_DIRECTORY,DPI,)

        print(f"Histogram Saved : {column}")

# =============================================================================
# 10. KDE Plot
# =============================================================================

def plot_kde(df: pd.DataFrame) -> None:
    """
    Plot KDE curves for numerical features.
    """

    print_section("KDE Plot")

    for column in NUMERICAL_FEATURES:
        if column not in df.columns:
                    continue

        plt.figure(figsize=FIGURE_SIZE)

        sns.kdeplot(
            data=df,
            x=column,
            fill=True,
            color="green"
        )

        plt.title(f"KDE Plot of {column}")

        plt.xlabel(column)

        plt.ylabel("Density")

        save_figure(f"{column}_kde.png",EDA_FIGURE_DIRECTORY, DPI,)

        print(f"KDE Plot Saved : {column}")

# =============================================================================
# 11. Box Plot
# =============================================================================

def plot_boxplot(df: pd.DataFrame) -> None:
    """
    Plot boxplots for numerical features.
    """

    print_section("Box Plot")

    for column in NUMERICAL_FEATURES:
        if column not in df.columns:
                    continue

        plt.figure(figsize=FIGURE_SIZE)

        sns.boxplot(
            data=df,
            x=column,
            color="orange"
        )

        plt.title(f"Box Plot of {column}")

        plt.xlabel(column)

        save_figure(f"{column}_boxplot.png",EDA_FIGURE_DIRECTORY, DPI,)

        print(f"Box Plot Saved : {column}")

# =============================================================================
# 12. Categorical Statistics
# =============================================================================

def categorical_statistics(df: pd.DataFrame) -> None:
    """
    Generate statistics for categorical features.
    """

    print_section("Categorical Feature Statistics")

    for column in CATEGORICAL_FEATURES:
        if column not in df.columns:
                    continue

        print(f"\nFeature : {column}")

        print("-" * 60)

        unique_values = df[column].nunique()

        value_counts = df[column].value_counts()

        percentage = (
            df[column]
            .value_counts(normalize=True)
            .mul(100)
            .round(2)
        )

        print(f"Unique Values : {unique_values}")

        print("\nValue Counts\n")

        print(value_counts)

        print("\nPercentage Distribution\n")

        print(percentage)

        report = pd.DataFrame({

            "Count": value_counts,

            "Percentage": percentage

        })

        save_dataframe(
        report,
        REPORT_DIRECTORY /
        f"{column}_distribution.csv",
        )

        print(f"{column} report saved.")

# =============================================================================
# 13. Count Plot
# =============================================================================
def plot_countplot(df: pd.DataFrame) -> None:
    """
    Plot countplots for categorical features.
    """

    print_section("Count Plot")

    for column in CATEGORICAL_FEATURES:
        if column not in df.columns:
                    continue

        plt.figure(figsize=(10,6))

        sns.countplot(

            data=df,

            x=column,

            hue=column,

            palette="viridis",

            legend=False

        )

        plt.xticks(rotation=45)

        plt.title(f"Count Plot of {column}")

        plt.xlabel(column)

        plt.ylabel("Count")

        save_figure(f"{column}_countplot.png",EDA_FIGURE_DIRECTORY, DPI,)

        print(f"Count Plot Saved : {column}")


# =============================================================================
# 14. Pie Chart
# =============================================================================

def plot_pie_chart(df: pd.DataFrame) -> None:
    """
    Plot pie charts for categorical features.
    """

    print_section("Pie Chart")

    for column in CATEGORICAL_FEATURES:
        if column not in df.columns:
                    continue

        plt.figure(figsize=(8, 8))

        df[column].value_counts().plot(
            kind="pie",
            autopct="%1.1f%%",
            startangle=90
        )

        plt.ylabel("")

        plt.title(f"Pie Chart of {column}")

        save_figure(f"{column}_piechart.png",EDA_FIGURE_DIRECTORY, DPI,)

        print(f"Pie Chart Saved : {column}")

# =============================================================================
# 15. Bivariate Analysis
# =============================================================================

def bivariate_analysis(df: pd.DataFrame) -> None:
    """
    Analyze relationship between numerical features and target.
    """

    print_section("Bivariate Analysis")

    for column in NUMERICAL_FEATURES:
        if column not in df.columns:
                    continue

        plt.figure(figsize=FIGURE_SIZE)

        sns.boxplot(
            data=df,
            x=TARGET_FEATURE,
            y=column,
            palette="Set2"
        )

        plt.title(f"{column} vs {TARGET_FEATURE}")

        save_figure(f"{column}_vs_target_boxplot.png",EDA_FIGURE_DIRECTORY, DPI,)

        print(f"Bivariate Plot Saved : {column}")

# =============================================================================
# 16. Correlation Analysis
# =============================================================================        

def correlation_analysis(df: pd.DataFrame) -> None:
    """
    Generate correlation matrix and heatmap.
    """

    print_section("Correlation Analysis")

    available_columns = [
    col
    for col in NUMERICAL_FEATURES
    if col in df.columns
    ]

    correlation_matrix = df[available_columns].corr()

    save_dataframe(
    correlation_matrix,
    REPORT_DIRECTORY /
    "correlation_matrix.csv",
    )

    plt.figure(figsize=(10,8))

    sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap="coolwarm",
        linewidths=0.5
    )

    plt.title("Correlation Heatmap")

    save_figure("correlation_heatmap.png",EDA_FIGURE_DIRECTORY, DPI,)

    print("Correlation Heatmap Saved.")

# =============================================================================
# 17. Multivariate Analysis
# =============================================================================

def multivariate_analysis(df: pd.DataFrame) -> None:
    """
    Perform pairplot analysis.
    """

    print_section("Multivariate Analysis")

    available_columns = [
    col
    for col in NUMERICAL_FEATURES
    if col in df.columns
    ]

    available_columns.append(TARGET_FEATURE)

    sns.pairplot(
    df[available_columns],
    hue=TARGET_FEATURE,
    )   

    save_figure(
    "pairplot.png",
    EDA_FIGURE_DIRECTORY,
    DPI,
    )

    plt.close()

    print("Pairplot Saved.")


# =============================================================================
# 18. Target Variable Analysis
# =============================================================================

def target_variable_analysis(df: pd.DataFrame) -> None:
    """
    Analyze the target variable.
    """

    print_section("Target Variable Analysis")

    print(df[TARGET_FEATURE].value_counts())

    print("\nPercentage Distribution\n")

    print(

        df[TARGET_FEATURE]

        .value_counts(normalize=True)

        .mul(100)

        .round(2)

    )

    plt.figure(figsize=(8,6))

    sns.countplot(
        data=df,
        x=TARGET_FEATURE,
        palette="viridis"
    )

    plt.title("Target Variable Distribution")

    save_figure("target_distribution.png",EDA_FIGURE_DIRECTORY, DPI,)

    print("Target Distribution Saved.")

# =============================================================================
# 19. Outlier Analysis
# =============================================================================

def outlier_analysis(df: pd.DataFrame) -> None:
    """
    Detect outliers using the IQR method.
    """

    print_section("Outlier Analysis")

    outlier_summary = []

    for column in NUMERICAL_FEATURES:
        if column not in df.columns:
            continue

        q1 = df[column].quantile(0.25)

        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - (1.5 * iqr)

        upper_bound = q3 + (1.5 * iqr)

        outliers = df[
            (df[column] < lower_bound)
            |
            (df[column] > upper_bound)
        ]

        outlier_count = len(outliers)

        outlier_summary.append({

            "Feature": column,

            "Outliers": outlier_count,

            "Lower Bound": lower_bound,

            "Upper Bound": upper_bound

        })

        plt.figure(figsize=FIGURE_SIZE)

        sns.boxplot(
            x=df[column],
            color="orange"
        )

        plt.title(f"Outlier Analysis - {column}")

        save_figure(f"{column}_outliers.png",EDA_FIGURE_DIRECTORY,DPI,)

        print(f"{column} -> {outlier_count} Outliers")

    outlier_report = pd.DataFrame(outlier_summary)

    save_dataframe(
    outlier_report,
    REPORT_DIRECTORY /
    "outlier_report.csv",
    )

    print("\nOutlier Report Saved.")

# =============================================================================
# 20. Business Observations
# =============================================================================

def business_observation(df: pd.DataFrame) -> None:
    """
    Generate business observations.
    """

    print_section("Business Observations")

    observations = [

        "# Business Observations\n",

        "- Attendance is an important academic indicator.\n",

        "- Students with higher CGPA generally belong to lower risk categories.\n",

        "- GPA from previous semesters strongly influences the current risk level.\n",

        "- Activity score and internship participation may contribute to better academic performance.\n",

        "- Library usage and project involvement can be useful supporting indicators.\n",

        "- Academic risk prediction enables early intervention for at-risk students.\n"

    ]

    with open(

        REPORT_DIRECTORY / "business_observations.md",

        "w",

        encoding="utf-8"

    ) as file:

        file.writelines(observations)

    print("Business Observation Report Saved.")


# =============================================================================
# 21. Generate EDA Report
# =============================================================================

def generate_eda_report() -> None:
    """
    Generate final EDA report.
    """

    print_section("Generating Final Report")

    report = [

        "# Exploratory Data Analysis Report\n\n",

        "## Generated Files\n\n",

        "- descriptive_statistics.csv\n",

        "- missing_values.csv\n",

        "- duplicate_records.csv\n",

        "- correlation_matrix.csv\n",

        "- outlier_report.csv\n",

        "- business_observations.md\n",

        "\n",

        "All visualizations are stored inside figures/eda/.\n"

    ]

    with open(

        REPORT_DIRECTORY / "eda_report.md",

        "w",

        encoding="utf-8"

    ) as file:

        file.writelines(report)

    print("EDA Report Generated.")

# =============================================================================
# 22. Run Complete EDA
# =============================================================================

def run_eda(df: pd.DataFrame) -> None:
    """
    Execute the complete Exploratory Data Analysis pipeline.
    """

    print("\nStarting Exploratory Data Analysis...\n")

    dataset_overview(df)

    missing_value_analysis(df)

    duplicate_record_analysis(df)

    numerical_statistics(df)

    plot_histogram(df)

    plot_kde(df)

    plot_boxplot(df)

    categorical_statistics(df)

    plot_countplot(df)

    plot_pie_chart(df)

    bivariate_analysis(df)

    correlation_analysis(df)

    multivariate_analysis(df)

    target_variable_analysis(df)

    outlier_analysis(df)

    business_observation(df)

    generate_eda_report()

    print("\n" + "=" * 80)

    print("EDA COMPLETED SUCCESSFULLY")

    print("=" * 80)