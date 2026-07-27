#Contains only project constants.
PROJECT_NAME = "Student Academic Risk Prediction"

TARGET_FEATURE = "risk_level"

NUMERICAL_FEATURES = [
    "attendance",
    "cgpa",
    "avg_current_grade",
    "certificates",
    "internships",
    "activity_score",
    "gpa_sem1",
    "gpa_sem2",
]

CATEGORICAL_FEATURES = [
    "department",
    "year",
    "gender",
    "residence",
    "school_type",
    "extra_curricular",
    "library_usage",
    "project_involvement",
    "grade_trend",
]