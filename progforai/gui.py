"""Tkinter graphical user interface for ProgForAi."""

import tkinter as tk
from tkinter import messagebox, ttk

from progforai import APP_NAME, VERSION
from progforai.data_handler import (
    load_dataset_summary,
    load_prediction_history,
    save_prediction_history,
)
from progforai.models import LoanApplicant
from progforai.predictor import LoanPredictorModel


def run_gui() -> None:
    """Launch the ProgForAi Loan Approval Predictor GUI."""
    predictor = LoanPredictorModel()

    root = tk.Tk()
    root.title(f"{APP_NAME} v{VERSION} - Loan Approval Predictor")

    # Input state variables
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

        # Show up to the last 5 predictions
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

    # Show dataset summary using CSV handler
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
