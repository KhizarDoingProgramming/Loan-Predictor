"""File handling utilities for CSV inspection and JSON prediction history."""

import csv
import json
import os


def load_dataset_summary(csv_path: str = "data/loan_data.csv") -> dict:
    """Read the loan CSV dataset and return basic summary statistics.

    Demonstrates file handling, csv.DictReader, loops, lists, dictionaries,
    and exception handling.
    """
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

                # Count approval outcomes using conditionals
                status = row.get("Loan_Status", "").strip()
                if status == "Y":
                    summary["approved_count"] += 1
                elif status == "N":
                    summary["rejected_count"] += 1

                # Count empty fields in the row using a list comprehension
                empty_fields = [val for val in row.values() if val is None or val.strip() == ""]
                summary["missing_values"] += len(empty_fields)

    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset file not found at: {csv_path}")
    except csv.Error as exc:
        raise ValueError(f"Error reading CSV file: {exc}")

    return summary


def load_prediction_history(json_path: str = "data/prediction_history.json") -> list:
    """Load saved prediction records from a JSON file."""
    if not os.path.exists(json_path):
        return []

    try:
        with open(json_path, mode="r", encoding="utf-8") as file:
            data = json.load(file)
            return data if isinstance(data, list) else []
    except (json.JSONDecodeError, OSError):
        return []


def save_prediction_history(
    record: dict, json_path: str = "data/prediction_history.json"
) -> None:
    """Append a prediction record dictionary to the JSON history file."""
    history = load_prediction_history(json_path)
    history.append(record)

    os.makedirs(os.path.dirname(json_path), exist_ok=True)
    with open(json_path, mode="w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)
