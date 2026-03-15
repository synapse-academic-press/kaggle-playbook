"""
Shared utility functions for The Kaggle Playbook code examples.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score


def load_competition_data(competition_name):
    """
    Load train and test CSV files.
    Tries Kaggle Notebooks path first, falls back to local directory.

    Args:
        competition_name: folder name on Kaggle (e.g., "titanic")

    Returns:
        train, test DataFrames
    """
    try:
        train = pd.read_csv(f"/kaggle/input/{competition_name}/train.csv")
        test = pd.read_csv(f"/kaggle/input/{competition_name}/test.csv")
    except FileNotFoundError:
        train = pd.read_csv("train.csv")
        test = pd.read_csv("test.csv")

    print(f"Training set: {train.shape[0]} rows, {train.shape[1]} columns")
    print(f"Test set:     {test.shape[0]} rows, {test.shape[1]} columns")
    return train, test


def missing_value_report(df):
    """
    Print a summary of missing values in a DataFrame.
    Only shows columns with at least 1 missing value.

    Args:
        df: pandas DataFrame
    """
    missing = df.isnull().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    if len(missing) == 0:
        print("No missing values found.")
        return

    pct = (missing / len(df) * 100).round(1)
    report = pd.DataFrame({"Missing": missing, "Percent": pct})
    print(report.to_string())


def evaluate_model(model, X, y, cv=5, scoring="accuracy"):
    """
    Run stratified k-fold cross-validation and print results.

    Args:
        model: sklearn-compatible classifier
        X: feature matrix
        y: target vector
        cv: number of folds (default 5)
        scoring: metric to use (default "accuracy")

    Returns:
        array of fold scores
    """
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=skf, scoring=scoring)

    model_name = type(model).__name__
    print(f"── {model_name} ──")
    print(f"CV scores: {scores.round(4)}")
    print(f"Mean:      {scores.mean():.4f} (+/- {scores.std():.4f})")

    return scores


def create_submission(test_ids, predictions, filename="submission.csv"):
    """
    Create a Kaggle submission file.

    Args:
        test_ids: PassengerId series from test set
        predictions: model predictions
        filename: output file name (default "submission.csv")
    """
    submission = pd.DataFrame({
        "PassengerId": test_ids,
        "Survived": predictions
    })
    submission.to_csv(filename, index=False)

    print(f"Submission saved: {filename}")
    print(f"Shape: {submission.shape}")
    print(submission.head())
