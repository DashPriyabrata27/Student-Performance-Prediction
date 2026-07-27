# Contains only paths.
from pathlib import Path

# =============================================================================
# Data
# =============================================================================

RAW_DATA_PATH = Path(
    "data/01_raw/student_performance.csv"
)

CLEANED_DATA_PATH = Path(
    "data/02_cleaned/cleaned_data.csv"
)

FEATURE_ENGINEERED_DATA_PATH = Path(
    "data/03_feature_engineered/feature_engineered_data.csv"
)

PROCESSED_DATA_PATH = Path(
    "data/04_processed/processed_data.csv"
)

# =============================================================================
# Reports
# =============================================================================

REPORT_DIRECTORY = Path("reports")

# =============================================================================
# Models
# =============================================================================

MODEL_DIRECTORY = Path("models")

# =============================================================================
# Figures
# =============================================================================

EDA_FIGURE_DIRECTORY = Path(
    "figures/eda"
)

PREPROCESSING_FIGURE_DIRECTORY = Path(
    "figures/preprocessing"
)

FEATURE_ENGINEERING_FIGURE_DIRECTORY = Path(
    "figures/feature_engineering"
)

MODEL_BUILDING_FIGURE_DIRECTORY = Path(
    "figures/model_building"
)