"""
Chapter 6: The Titanic Walkthrough — Start to Submission
The Kaggle Playbook — Companion Code

This script walks through the complete Titanic competition pipeline:
Load → Explore → Clean → Engineer → Encode → Model → Submit
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import confusion_matrix, classification_report

# ── Step 1: Load the Data ──────────────────────────────────────────

# On Kaggle Notebooks, use: /kaggle/input/titanic/
# Locally, place train.csv and test.csv in this folder
try:
    train = pd.read_csv("/kaggle/input/titanic/train.csv")
    test = pd.read_csv("/kaggle/input/titanic/test.csv")
except FileNotFoundError:
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

print(f"Training set: {train.shape[0]} rows, {train.shape[1]} columns")
print(f"Test set:     {test.shape[0]} rows, {test.shape[1]} columns")
print()
print(train.head())

# ── Step 2: Explore ────────────────────────────────────────────────

# Check for missing values
print("\n── Missing Values ──")
print(train.isnull().sum())

# Survival rate by gender
print("\n── Survival Rate by Gender ──")
print(train.groupby("Sex")["Survived"].mean())

# Survival rate by class
print("\n── Survival Rate by Passenger Class ──")
print(train.groupby("Pclass")["Survived"].mean())

# Quick visualizations
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

# Survival by gender
train.groupby("Sex")["Survived"].mean().plot(
    kind="bar", ax=axes[0], color=["#808080", "#B0B0B0"]
)
axes[0].set_title("Survival Rate by Gender")
axes[0].set_ylabel("Survival Rate")
axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=0)

# Survival by class
train.groupby("Pclass")["Survived"].mean().plot(
    kind="bar", ax=axes[1], color=["#606060", "#808080", "#B0B0B0"]
)
axes[1].set_title("Survival Rate by Class")
axes[1].set_ylabel("Survival Rate")

# Age distribution
train[train["Survived"] == 1]["Age"].hist(
    ax=axes[2], bins=30, alpha=0.7, label="Survived", color="#808080"
)
train[train["Survived"] == 0]["Age"].hist(
    ax=axes[2], bins=30, alpha=0.5, label="Not Survived", color="#C0C0C0"
)
axes[2].set_title("Age Distribution by Survival")
axes[2].legend()

plt.tight_layout()
plt.savefig("eda_plots.png", dpi=150)
plt.show()

# ── Step 3: Clean ──────────────────────────────────────────────────

# Combine train and test for consistent processing
# Keep track of training set size to split back later
train_len = len(train)
target = train["Survived"]
combined = pd.concat([train.drop("Survived", axis=1), test], ignore_index=True)

# Fill missing Age with median
combined["Age"].fillna(combined["Age"].median(), inplace=True)

# Fill missing Embarked with mode (most common port)
combined["Embarked"].fillna(combined["Embarked"].mode()[0], inplace=True)

# Fill missing Fare with median (1 missing in test set)
combined["Fare"].fillna(combined["Fare"].median(), inplace=True)

# Drop Cabin (too many missing) and Ticket (not useful as-is)
combined.drop(["Cabin", "Ticket"], axis=1, inplace=True)

print("── After Cleaning ──")
print(combined.isnull().sum())

# ── Step 4: Engineer Features ──────────────────────────────────────

# Extract title from Name
combined["Title"] = combined["Name"].str.extract(r" ([A-Za-z]+)\.", expand=False)

# Group rare titles
title_mapping = {
    "Mr": "Mr", "Miss": "Miss", "Mrs": "Mrs", "Master": "Master",
    "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare",
    "Mlle": "Miss", "Ms": "Miss", "Mme": "Mrs", "Sir": "Rare",
    "Lady": "Rare", "Capt": "Rare", "Don": "Rare", "Dona": "Rare",
    "Countess": "Rare", "Jonkheer": "Rare"
}
combined["Title"] = combined["Title"].map(title_mapping).fillna("Rare")

print("\n── Title Distribution ──")
print(combined["Title"].value_counts())

# Family size
combined["FamilySize"] = combined["SibSp"] + combined["Parch"] + 1
combined["IsAlone"] = (combined["FamilySize"] == 1).astype(int)

# Fare bins — use training data to define bin edges
fare_bins = [0, 7.91, 14.454, 31.0, 600]
fare_labels = [0, 1, 2, 3]
combined["FareBin"] = pd.cut(
    combined["Fare"], bins=fare_bins, labels=fare_labels, include_lowest=True
).astype(int)

# Drop columns we no longer need
combined.drop(["Name", "PassengerId", "SibSp", "Parch", "Fare"], axis=1, inplace=True)

print("\n── Engineered Features ──")
print(combined.head())

# ── Step 5: Encode ─────────────────────────────────────────────────

# One-hot encode categorical columns
combined = pd.get_dummies(combined, columns=["Sex", "Embarked", "Title"], drop_first=False)

# Ensure all columns are numeric
print(f"\n── Final Feature Set: {combined.shape[1]} columns ──")
print(combined.dtypes)

# ── Split back into train and test ─────────────────────────────────

X_train = combined.iloc[:train_len]
X_test = combined.iloc[train_len:]
y_train = target

print(f"\nTraining features: {X_train.shape}")
print(f"Test features:     {X_test.shape}")

# ── Step 6: Decision Tree (Baseline) ──────────────────────────────

dt = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_scores = cross_val_score(dt, X_train, y_train, cv=5, scoring="accuracy")

print(f"\n── Decision Tree ──")
print(f"CV scores: {dt_scores.round(4)}")
print(f"Mean:      {dt_scores.mean():.4f} (+/- {dt_scores.std():.4f})")

# Confusion matrix on full training set (for illustration)
dt.fit(X_train, y_train)
dt_pred = dt.predict(X_train)
print("\nConfusion Matrix (training set):")
print(confusion_matrix(y_train, dt_pred))
print("\nClassification Report:")
print(classification_report(y_train, dt_pred))

# ── Step 7: Random Forest (Improved Model) ────────────────────────

rf = RandomForestClassifier(
    n_estimators=100,   # 100 trees in the forest
    max_depth=7,        # limit depth to reduce overfitting
    random_state=42,
    n_jobs=-1           # use all CPU cores
)
rf_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy")

print(f"\n── Random Forest ──")
print(f"CV scores: {rf_scores.round(4)}")
print(f"Mean:      {rf_scores.mean():.4f} (+/- {rf_scores.std():.4f})")

# Feature importance
rf.fit(X_train, y_train)
importance = pd.Series(rf.feature_importances_, index=X_train.columns)
importance = importance.sort_values(ascending=True)

plt.figure(figsize=(8, 5))
importance.plot(kind="barh", color="#808080")
plt.title("Feature Importance — Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("feature_importance.png", dpi=150)
plt.show()

# ── Step 8: Submit ─────────────────────────────────────────────────

# Generate predictions on test set
predictions = rf.predict(X_test)

# Create submission file
submission = pd.DataFrame({
    "PassengerId": test["PassengerId"],
    "Survived": predictions.astype(int)
})

submission.to_csv("submission.csv", index=False)
print(f"\n── Submission Created ──")
print(f"File: submission.csv")
print(f"Shape: {submission.shape}")
print(submission.head())

print("\nUpload submission.csv to https://www.kaggle.com/competitions/titanic/submit")
print("Congratulations — you just completed your first Kaggle submission!")
