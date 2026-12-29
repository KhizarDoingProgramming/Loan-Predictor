"""ProgForAi - Loan Approval Predictor.

A Python learning and machine learning application that predicts loan approval
status while demonstrating core Python concepts: variables, data types,
operators, conditionals, loops, lists, dictionaries, functions, OOP/classes,
file handling, CSV, JSON, modules, and exception handling.
"""

import csv
import json
import os
from datetime import datetime
import tkinter as tk
from tkinter import messagebox, ttk

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

APP_NAME = "ProgForAi"
VERSION = "1.0.0"
DATA_PATH = "data/loan_data.csv"
HISTORY_PATH = "data/prediction_history.json"

# Dictionaries mapping categorical text inputs to numeric values for the ML model
GENDER_MAP = {"Male": 1, "Female": 0}
MARRIED_MAP = {"Yes": 1, "No": 0}
EDUCATION_MAP = {"Graduate": 0, "Not Graduate": 1}
SELF_EMPLOYED_MAP = {"No": 0, "Yes": 1}
PROPERTY_AREA_MAP = {"Rural": 0, "Semiurban": 1, "Urban": 2}


class LoanApplicant:
    """Represents a loan applicant and handles validation and feature encoding."""

    def __init__(
        self,
        gender: str,
        married: str,
        dependents: str,
        education: str,
        self_employed: str,
        applicant_income: float,
        coapplicant_income: float,
        loan_amount: float,
        loan_amount_term: float,
        credit_history: float,
        property_area: str,
    ):
        self.gender = gender
        self.married = married
        self.dependents = dependents.strip()
        self.education = education
        self.self_employed = self_employed
        self.property_area = property_area

        self.applicant_income = float(applicant_income)
        self.coapplicant_income = float(coapplicant_income)
        self.loan_amount = float(loan_amount)
        self.loan_amount_term = float(loan_amount_term)
        self.credit_history = float(credit_history)

        self.validate()

    def validate(self) -> None:
        """Validate numeric ranges and required fields."""
        if self.applicant_income < 0 or self.coapplicant_income < 0:
            raise ValueError("Income values cannot be negative.")
        if self.loan_amount <= 0:
            raise ValueError("Loan amount must be greater than 0.")
        if self.loan_amount_term <= 0:
            raise ValueError("Loan term must be greater than 0.")
        if self.credit_history not in (0.0, 1.0):
            raise ValueError("Credit history must be 1.0 or 0.0.")

    def total_income(self) -> float:
        """Return combined applicant and coapplicant income."""
        return self.applicant_income + self.coapplicant_income

    def income_to_loan_ratio(self) -> float:
        """Return total income divided by loan amount."""
        if self.loan_amount <= 0:
            return 0.0
        return self.total_income() / self.loan_amount

    def _parse_dependents(self) -> int:
        """Convert dependents string (e.g., '0', '3+') into an integer."""
        if not self.dependents:
            return 0
        first_char = self.dependents[0]
        if first_char.isdigit():
            return int(first_char)
        raise ValueError(f"Invalid dependents value: '{self.dependents}'")

    def to_feature_dict(self) -> dict:
        """Convert applicant attributes into a numeric dictionary for the model."""
        return {
            "Gender": GENDER_MAP.get(self.gender, 1),
            "Married": MARRIED_MAP.get(self.married, 1),
            "Dependents": self._parse_dependents(),
            "Education": EDUCATION_MAP.get(self.education, 0),
            "Self_Employed": SELF_EMPLOYED_MAP.get(self.self_employed, 0),
            "ApplicantIncome": self.applicant_income,
            "CoapplicantIncome": self.coapplicant_income,
            "LoanAmount": self.loan_amount,
            "Loan_Amount_Term": self.loan_amount_term,
            "Credit_History": self.credit_history,
            "Property_Area": PROPERTY_AREA_MAP.get(self.property_area, 2),
        }

    def to_dict(self) -> dict:
        """Return a human-readable dictionary representation of the applicant."""
        return {
            "gender": self.gender,
            "married": self.married,
            "dependents": self.dependents,
            "education": self.education,
            "self_employed": self.self_employed,
            "applicant_income": self.applicant_income,
            "coapplicant_income": self.coapplicant_income,
            "total_income": self.total_income(),
            "loan_amount": self.loan_amount,
            "loan_amount_term": self.loan_amount_term,
            "credit_history": self.credit_history,
            "property_area": self.property_area,
        }


class PredictionResult:
    """Stores the outcome of a loan prediction along with risk assessment."""

    def __init__(self, applicant: LoanApplicant, approved: bool, confidence: float):
        self.applicant = applicant
        self.approved = approved
        self.confidence = confidence
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.risk_level = self._calculate_risk_level()

    def _calculate_risk_level(self) -> str:
        """Determine risk level using conditionals based on approval and confidence."""
        if self.approved and self.confidence >= 0.75:
            return "Low"
        elif self.approved:
            return "Medium"
        return "High"

    def status_text(self) -> str:
        """Return human-readable approval status."""
        return "APPROVED" if self.approved else "REJECTED"

    def summary(self) -> str:
        """Return a formatted multi-line summary for display."""
        return (
            f"Status: {self.status_text()}\n"
            f"Confidence: {self.confidence:.2%}\n"
            f"Risk Level: {self.risk_level}\n"
            f"Total Income: {self.applicant.total_income():,.2f}\n"
            f"Income-to-Loan Ratio: {self.applicant.income_to_loan_ratio():.2f}"
        )

    def to_dict(self) -> dict:
        """Convert prediction result to a JSON-serializable dictionary."""
        return {
            "timestamp": self.timestamp,
            "status": self.status_text(),
            "confidence": round(self.confidence, 4),
            "risk_level": self.risk_level,
            "applicant": self.applicant.to_dict(),
        }


class LoanPredictorModel:
    """Trains a RandomForestClassifier on loan data and predicts approval."""

    def __init__(self, csv_path: str = DATA_PATH):
        self.csv_path = csv_path
        self.model = RandomForestClassifier(n_estimators=50, random_state=42)
        self.feature_columns = []
        self._train()

    def _train(self) -> None:
        """Load dataset, clean missing values, encode categories, and fit the model."""
        df = pd.read_csv(self.csv_path)

        cols_to_fix = [
            "Gender",
            "Married",
            "Dependents",
            "Self_Employed",
            "Credit_History",
            "Loan_Amount_Term",
        ]
        for col in cols_to_fix:
            df[col] = df[col].fillna(df[col].mode()[0])

        df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

        le = LabelEncoder()
        cat_cols = [
            "Gender",
            "Married",
            "Dependents",
            "Education",
            "Self_Employed",
            "Property_Area",
            "Loan_Status",
        ]
        for col in cat_cols:
            df[col] = le.fit_transform(df[col].astype(str))

        X = df.drop(["Loan_ID", "Loan_Status"], axis=1)
        y = df["Loan_Status"]

        self.feature_columns = list(X.columns)
        self.model.fit(X, y)

    def predict(self, applicant: LoanApplicant) -> PredictionResult:
        """Predict loan approval for a LoanApplicant instance."""
        feature_dict = applicant.to_feature_dict()
        input_df = pd.DataFrame([feature_dict])[self.feature_columns]

        prediction = int(self.model.predict(input_df)[0])
        probability = float(self.model.predict_proba(input_df)[0][1])

        return PredictionResult(
            applicant=applicant,
            approved=(prediction == 1),
            confidence=probability,
        )


def load_dataset_summary(csv_path: str = DATA_PATH) -> dict:
    """Read the loan CSV dataset and return basic summary statistics."""
    summary = {
        "total_rows": 0,
        "approved_count": 0,
        "rejected_count": 0,
        "missing_values": 0,
    }

    try:
        with open(csv_path, mode="r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                summary["total_rows"] += 1

                status = row.get("Loan_Status", "").strip()
                if status == "Y":
                    summary["approved_count"] += 1
                elif status == "N":
                    summary["rejected_count"] += 1

                empty_fields = [val for val in row.values() if val is None or val.strip() == ""]
                summary["missing_values"] += len(empty_fields)

    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file not found at: {csv_path}")
    except csv.Error as exc:
        raise ValueError(f"Error reading CSV file: {exc}")

    return summary


def load_prediction_history(json_path: str = HISTORY_PATH) -> list:
    """Load saved prediction records from a JSON file."""
    if not os.path.exists(json_path):
        return []

    try:
        with open(json_path, mode="r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_prediction_history(record: dict, json_path: str = HISTORY_PATH) -> None:
    """Append a prediction record dictionary to the JSON history file."""
    history = load_prediction_history(json_path)
    history.append(record)

    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, mode="w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)


def run_gui() -> None:
    """Launch the ProgForAi Loan Approval Predictor GUI."""
    predictor = LoanPredictorModel()

    root = tk.Tk()
    root.title(f"{APP_NAME} v{VERSION} - Loan Approval Predictor")

    gender_var = tk.StringVar(value="Male")
    married_var = tk.StringVar(value="Yes")
    dependents_var = tk.StringVar(value="0")
    education_var = tk.StringVar(value="Graduate")
    self_employed_var = tk.StringVar(value="No")
    app_income_var = tk.StringVar(value="5000")
    coapp_income_var = tk.StringVar(value="0")
    loan_amount_var = tk.StringVar(value="150")
    term_var = tk.StringVar(value="360")
    credit_var = tk.StringVar(value="1.0")
    property_var = tk.StringVar(value="Urban")

    def submit() -> None:
        """Validate form inputs, run prediction, and save result to JSON history."""
        try:
            applicant = LoanApplicant(
                gender=gender_var.get(),
                married=married_var.get(),
                dependents=dependents_var.get(),
                education=education_var.get(),
                self_employed=self_employed_var.get(),
                applicant_income=float(app_income_var.get() or 5000),
                coapplicant_income=float(coapp_income_var.get() or 0),
                loan_amount=float(loan_amount_var.get() or 150),
                loan_amount_term=float(term_var.get() or 360),
                credit_history=float(credit_var.get() or 1.0),
                property_area=property_var.get(),
            )

            result = predictor.predict(applicant)
            save_prediction_history(result.to_dict())
            messagebox.showinfo(f"{APP_NAME} - Loan Result", result.summary())

        except ValueError as exc:
            messagebox.showerror("Invalid Input", f"Validation Error: {exc}")
        except Exception as exc:
            messagebox.showerror("Error", f"Unexpected error: {exc}")

    def show_history() -> None:
        """Display recent predictions loaded from JSON history."""
        history = load_prediction_history()
        if not history:
            messagebox.showinfo(f"{APP_NAME} - History", "No predictions recorded yet.")
            return

        recent = history[-5:]
        lines = []
        for idx, item in enumerate(reversed(recent), start=1):
            lines.append(
                f"{idx}. [{item['timestamp']}] {item['status']} "
                f"({item['confidence']:.1%}, Risk: {item['risk_level']})"
            )
        messagebox.showinfo(f"{APP_NAME} - Recent Predictions", "\n".join(lines))

    frame = ttk.Frame(root, padding="20")
    frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))

    ttk.Label(
        frame,
        text=f"{APP_NAME}: Loan Approval Predictor",
        font=("Helvetica", 13, "bold"),
    ).grid(row=0, column=0, columnspan=2, pady=(0, 4))

    try:
        stats = load_dataset_summary()
        stats_text = (
            f"Dataset: {stats['total_rows']} records | "
            f"Approved: {stats['approved_count']} | "
            f"Rejected: {stats['rejected_count']}"
        )
    except Exception:
        stats_text = "Dataset loaded"

    ttk.Label(frame, text=stats_text, font=("Helvetica", 9)).grid(
        row=1, column=0, columnspan=2, pady=(0, 10)
    )

    fields = [
        ("Gender", ttk.Combobox(frame, textvariable=gender_var, values=["Male", "Female"], state="readonly")),
        ("Married", ttk.Combobox(frame, textvariable=married_var, values=["Yes", "No"], state="readonly")),
        ("Dependents (0,1,2,3+)", ttk.Entry(frame, textvariable=dependents_var)),
        ("Education", ttk.Combobox(frame, textvariable=education_var, values=["Graduate", "Not Graduate"], state="readonly")),
        ("Self Employed", ttk.Combobox(frame, textvariable=self_employed_var, values=["No", "Yes"], state="readonly")),
        ("Applicant Income", ttk.Entry(frame, textvariable=app_income_var)),
        ("Coapplicant Income", ttk.Entry(frame, textvariable=coapp_income_var)),
        ("Loan Amount", ttk.Entry(frame, textvariable=loan_amount_var)),
        ("Term (Days)", ttk.Entry(frame, textvariable=term_var)),
        ("Credit History", ttk.Combobox(frame, textvariable=credit_var, values=["1.0", "0.0"], state="readonly")),
        ("Property Area", ttk.Combobox(frame, textvariable=property_var, values=["Urban", "Semiurban", "Rural"], state="readonly")),
    ]

    for i, (label_text, widget) in enumerate(fields, start=2):
        ttk.Label(frame, text=label_text).grid(row=i, column=0, sticky=tk.W, pady=3, padx=5)
        widget.grid(row=i, column=1, sticky=(tk.W, tk.E), pady=3, padx=5)

    btn_frame = ttk.Frame(frame)
    btn_frame.grid(row=len(fields) + 2, column=0, columnspan=2, pady=15)

    ttk.Button(btn_frame, text="Predict Loan Status", command=submit).pack(side=tk.LEFT, padx=5)
    ttk.Button(btn_frame, text="View History", command=show_history).pack(side=tk.LEFT, padx=5)

    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f"{width}x{height}+{x}+{y}")

    root.mainloop()


if __name__ == "__main__":
    run_gui()
