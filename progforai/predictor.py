"""Machine learning model wrapper for ProgForAi loan prediction."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from progforai.models import LoanApplicant, PredictionResult


class LoanPredictorModel:
    """Trains a RandomForestClassifier on loan data and predicts approval."""

    def __init__(self, csv_path: str = "data/loan_data.csv"):
        self.csv_path = csv_path
        self.model = RandomForestClassifier(n_estimators=50, random_state=42)
        self.feature_columns = []
        self._train()

    def _train(self) -> None:
        """Load dataset, clean missing values, encode categories, and fit the model."""
        df = pd.read_csv(self.csv_path)

        # Fill missing categorical/discrete values with mode using a loop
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

        # Fill missing numeric loan amount with median
        df["LoanAmount"] = df["LoanAmount"].fillna(df["LoanAmount"].median())

        # Encode categorical text columns into numbers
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
