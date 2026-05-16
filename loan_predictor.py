import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import tkinter as tk
from tkinter import messagebox, ttk

def prepare_model():
    df = pd.read_csv("data/loan_data.csv")
    cols_to_fix = ['Gender', 'Married', 'Dependents', 'Self_Employed', 'Credit_History', 'Loan_Amount_Term']
    for col in cols_to_fix:
        df[col] = df[col].fillna(df[col].mode()[0])
    df['LoanAmount'] = df['LoanAmount'].fillna(df['LoanAmount'].median())

    le = LabelEncoder()
    cat_cols = ['Gender', 'Married', 'Dependents', 'Education', 'Self_Employed', 'Property_Area', 'Loan_Status']
    for col in cat_cols:
        df[col] = le.fit_transform(df[col].astype(str))

    X = df.drop(['Loan_ID', 'Loan_Status'], axis=1)
    y = df['Loan_Status']
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model, X.columns

model, feature_columns = prepare_model()

def run_gui():
    root = tk.Tk()
    root.title("Loan Approval Predictor")
    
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
    
    def submit():
        try:
            data = {
                'Gender': 1 if gender_var.get() == 'Male' else 0,
                'Married': 1 if married_var.get() == 'Yes' else 0,
                'Dependents': int(dependents_var.get()[0]) if dependents_var.get() else 0,
                'Education': 0 if education_var.get() == 'Graduate' else 1,
                'Self_Employed': 1 if self_employed_var.get() == 'Yes' else 0,
                'ApplicantIncome': float(app_income_var.get() or 5000),
                'CoapplicantIncome': float(coapp_income_var.get() or 0),
                'LoanAmount': float(loan_amount_var.get() or 150),
                'Loan_Amount_Term': float(term_var.get() or 360),
                'Credit_History': float(credit_var.get() or 1.0),
                'Property_Area': 2 if property_var.get() == 'Urban' else (1 if property_var.get() == 'Semiurban' else 0)
            }
            
            input_df = pd.DataFrame([data])[feature_columns]
            prediction = model.predict(input_df)[0]
            prob = model.predict_proba(input_df)[0][1]
            
            result = "APPROVED" if prediction == 1 else "REJECTED"
            msg = f"Result: {result}\nConfidence: {prob:.2%}"
            
            messagebox.showinfo("Loan Result", msg)
            root.destroy()
            
        except Exception as e:
            messagebox.showerror("Invalid Input", f"Error: {str(e)}")
            
    frame = ttk.Frame(root, padding="20")
    frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
    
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
        ("Property Area", ttk.Combobox(frame, textvariable=property_var, values=["Urban", "Semiurban", "Rural"], state="readonly"))
    ]
    
    ttk.Label(frame, text="Enter Applicant Details", font=("Helvetica", 12, "bold")).grid(row=0, column=0, columnspan=2, pady=(0, 10))
    
    for i, (label_text, widget) in enumerate(fields, start=1):
        ttk.Label(frame, text=label_text).grid(row=i, column=0, sticky=tk.W, pady=3, padx=5)
        widget.grid(row=i, column=1, sticky=(tk.W, tk.E), pady=3, padx=5)
        
    ttk.Button(frame, text="Predict Loan Status", command=submit).grid(row=len(fields)+1, column=0, columnspan=2, pady=15)
    
    root.update_idletasks()
    width = root.winfo_width()
    height = root.winfo_height()
    x = (root.winfo_screenwidth() // 2) - (width // 2)
    y = (root.winfo_screenheight() // 2) - (height // 2)
    root.geometry(f'{width}x{height}+{x}+{y}')
    
    root.mainloop()

if __name__ == "__main__":
    run_gui()
