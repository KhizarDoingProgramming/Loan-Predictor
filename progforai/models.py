"""Data models for ProgForAi demonstrating OOP, data types, operators, and validation."""

from datetime import datetime

# Dictionaries mapping categorical text inputs to numeric values for the ML model
GENDER_MAP = {"Male": 1, "Female": 0}
MARRIED_MAP = {"Yes": 1, "No": 0}
EDUCATION_MAP = {"Graduate": 0, "Not Graduate": 1}
SELF_EMPLOYED_MAP = {"No": 0, "Yes": 1}
PROPERTY_AREA_MAP = {"Rural": 0, "Semiurban": 1, "Urban": 2}


class LoanApplicant:
    """Represents a loan applicant and handles input validation and feature encoding."""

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
        # String attributes
        self.gender = gender
        self.married = married
        self.dependents = dependents.strip()
        self.education = education
        self.self_employed = self_employed
        self.property_area = property_area

        # Numeric attributes (float)
        self.applicant_income = float(applicant_income)
        self.coapplicant_income = float(coapplicant_income)
        self.loan_amount = float(loan_amount)
        self.loan_amount_term = float(loan_amount_term)
        self.credit_history = float(credit_history)

        self.validate()

    def validate(self) -> None:
        """Validate numeric ranges and required fields, raising ValueError on bad input."""
        if self.applicant_income < 0 or self.coapplicant_income < 0:
            raise ValueError("Income values cannot be negative.")
        if self.loan_amount <= 0:
            raise ValueError("Loan amount must be greater than 0.")
        if self.loan_amount_term <= 0:
            raise ValueError("Loan term must be greater than 0.")
        if self.credit_history not in (0.0, 1.0):
            raise ValueError("Credit history must be 1.0 or 0.0.")

    def total_income(self) -> float:
        """Return combined applicant and coapplicant income using addition operator."""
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
        # Handle '3+' by taking the leading digit
        first_char = self.dependents[0]
        if first_char.isdigit():
            return int(first_char)
        raise ValueError(f"Invalid dependents value: '{self.dependents}'")

    def to_feature_dict(self) -> dict:
        """Convert applicant attributes into a numeric dictionary for model prediction."""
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
