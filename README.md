Student-Performance-Prediction/
│
├── .vscode/
│   ├── settings.json
│   └── extensions.json
│
├── main.py
│
├── config/
│   └── config.py
│
├── data/
│   │
│   ├── 01_raw/
│   │   └── student_performance.csv
│   │
│   ├── 02_cleaned/
│   │   └── cleaned_data.csv
│   │
│   ├── 03_feature_engineered/
│   │   └── feature_engineered_data.csv
│   │
│   ├── 04_processed/
│   │   └── processed_data.csv
│   │
│   ├── 05_train/
│   │   ├── X_train.csv
│   │   └── y_train.csv
│   │
│   └── 06_test/
│       ├── X_test.csv
│       └── y_test.csv
│
├── src/
│   ├── problem_statement.py ---
│   ├── data_collection.py --- 
│   ├── data_understanding.py ---
│   ├── eda.py ---
│   ├── data_preprocessing.py ---
│   ├── feature_engineering.py --- 
│   ├── train_test_split.py  --- 
│   ├── model_building.py ----
│   ├── hyperparameter_tuning.py ----
│   ├── model_evaluation.py ----
│   ├── error_analysis.py ----
│   └── utils.py ---- 
│
├── models/
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   └── best_model.pkl
│
├── reports/
|    │
|    ├── dataset_summary.txt
|    ├── column_information.csv
|    ├── data_types.csv
|    └── missing_values.csv
│
├── figures/
│   ├── eda/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── model_building/
│   ├── evaluation/
│   └── business/
│
├── deployment/
│   ├── app.py
│   └── prediction.py
│
├── requirements.txt
├── README.md
├── .gitignore
└── LICENSE