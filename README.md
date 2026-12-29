# ProgForAi

A Python learning and machine learning application that predicts loan approval status based on applicant data, built with Python, scikit-learn, and Tkinter.

## Features
- Loan approval prediction using `RandomForestClassifier`
- Confidence score, risk level, and income-to-loan ratio calculation
- Dataset summary inspection from CSV
- Prediction history logging to JSON
- Desktop GUI built with Tkinter

## Python Concepts Demonstrated
- **Variables, Data Types & Operators**: Applicant attributes, numeric conversions, and financial ratios in `progforai/models.py`
- **Conditionals & Loops**: Input validation, risk-level classification, CSV row scanning, and missing-value imputation
- **Lists & Dictionaries**: Category-to-number mappings, feature dictionaries, and prediction history lists
- **Functions & Modules**: Modular package layout under `progforai/`
- **OOP / Classes**: `LoanApplicant`, `PredictionResult`, and `LoanPredictorModel`
- **File Handling, CSV & JSON**: Reading `data/loan_data.csv` with `csv.DictReader` and saving/loading `data/prediction_history.json` with `json`
- **Exception Handling**: `try/except` blocks for file I/O, CSV parsing, JSON decoding, and input validation

## Project Structure
```
.
├── data/
│   └── loan_data.csv
├── progforai/
│   ├── __init__.py
│   ├── data_handler.py
│   ├── gui.py
│   ├── models.py
│   └── predictor.py
├── loan_predictor.py
└── README.md
```

## Setup & Usage
1. Install dependencies:
   ```bash
   pip install pandas scikit-learn
   ```
2. Run the application:
   ```bash
   python loan_predictor.py
   ```
