"""
===============================================================
Project Title:
Student Performance Prediction using Machine Learning
===============================================================

Author      : Ram
Project Type: Regression
Language    : Python
IDE         : Visual Studio Code

===============================================================
1. Business Problem
===============================================================

Educational institutions often struggle to identify students
who may perform poorly in academic examinations before the
final results are announced.

An early prediction system can help teachers and institutions
provide personalized guidance and improve student performance.

===============================================================
2. Machine Learning Problem
===============================================================

Develop a Machine Learning Regression model that predicts
a student's Mathematics Score based on several academic,
demographic, and personal attributes.

Target Variable

    • Math Score

===============================================================
3. Objectives
===============================================================

✔ Understand the dataset.

✔ Perform Exploratory Data Analysis (EDA).

✔ Clean and preprocess the data.

✔ Engineer meaningful features.

✔ Train multiple regression models.

✔ Compare model performance.

✔ Select the best-performing model.

✔ Save the trained model.

✔ Deploy the prediction model.

===============================================================
4. Scope
===============================================================

The project covers the complete Machine Learning workflow:

• Data Collection

• Data Understanding

• Exploratory Data Analysis

• Data Preprocessing

• Feature Engineering

• Train-Test Split

• Model Building

• Hyperparameter Tuning

• Model Evaluation

• Error Analysis

• Business Conclusion

===============================================================
5. Expected Outcome
===============================================================

The final model should accurately predict a student's
Mathematics Score using the available input features.

The model should assist educational institutions in making
data-driven decisions for student improvement.

===============================================================
6. Dataset Description
===============================================================

Input Features

• Gender

• Race/Ethnicity

• Parental Level of Education

• Lunch

• Test Preparation Course

• Reading Score

• Writing Score

Target Feature

• Math Score

===============================================================
7. Machine Learning Workflow
===============================================================

Problem Statement
        ↓
Data Collection
        ↓
Data Understanding
        ↓
Exploratory Data Analysis
        ↓
Data Preprocessing
        ↓
Feature Engineering
        ↓
Train-Test Split
        ↓
Model Building
        ↓
Hyperparameter Tuning
        ↓
Model Evaluation
        ↓
Error Analysis
        ↓
Business Conclusion

===============================================================
8. Libraries Used
===============================================================

• NumPy

• Pandas

• Matplotlib

• Seaborn

• Scikit-Learn

• XGBoost

• CatBoost

===============================================================
9. Models to be Trained
===============================================================

• Linear Regression

• Ridge Regression

• Lasso Regression

• ElasticNet

• Decision Tree Regressor

• Random Forest Regressor

• Gradient Boosting Regressor

• XGBoost Regressor

• CatBoost Regressor

===============================================================
10. Evaluation Metrics
===============================================================

• Mean Absolute Error (MAE)

• Mean Squared Error (MSE)

• Root Mean Squared Error (RMSE)

• R² Score

• Adjusted R²

===============================================================
11. Folder Structure
===============================================================

Student-Performance-Prediction/

├── data/

├── src/

├── models/

├── reports/

├── figures/

├── deployment/

├── main.py

===============================================================
12. End of Documentation
===============================================================
"""


def display_project_information():
    """
    Display the project overview.
    """

    print("=" * 70)
    print("Student Performance Prediction using Machine Learning")
    print("=" * 70)

    print("\nProject Type : Regression")
    print("Target       : Mathematics Score")
    print("Language     : Python")
    print("IDE          : Visual Studio Code")

    print("\nMachine Learning Workflow")

    workflow = [
        "Problem Statement",
        "Data Collection",
        "Data Understanding",
        "Exploratory Data Analysis",
        "Data Preprocessing",
        "Feature Engineering",
        "Train-Test Split",
        "Model Building",
        "Hyperparameter Tuning",
        "Model Evaluation",
        "Error Analysis",
        "Business Conclusion"
    ]

    for step_number, step in enumerate(workflow, start=1):
        print(f"{step_number}. {step}")

    print("\nProject Initialized Successfully.")