"""
Chapter 13: Your Second Competition — Spaceship Titanic
The Kaggle Playbook — Companion Code

Applies the full First Medal Framework:
EXPLORE → BUILD → IMPROVE → SUBMIT → SHOWCASE
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import lightgbm as lgb

# ── Step 1: Load the Data ──────────────────────────────────────────

try:
    train = pd.read_csv("/kaggle/input/spaceship-titanic/train.csv")
    test = pd.read_csv("/kaggle/input/spaceship-titanic/test.csv")
except FileNotFoundError:
    train = pd.read_csv("train.csv")
    test = pd.read_csv("test.csv")

print(f"Training set: {train.shape[0]} rows, {train.shape[1]} columns")
print(f"Test set:     {test.shape[0]} rows, {test.shape[1]} columns")
print()
print(train.head())

# ── Step 2: Quick EDA ──────────────────────────────────────────────

# Target distribution
print("\n── Target Distribution ──")
print(train["Transported"].value_counts(normalize=True))

# Missing values
print("\n── Missing Values ──")
print(train.isnull().sum())

# Spending columns
spend_cols = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
print("\n── Spending Summary ──")
print(train[spend_cols].describe().round(1))

# CryoSleep signal — strong predictor
print("\n── CryoSleep vs Transported ──")
print(train.groupby("CryoSleep")["Transported"].mean())

# ── Step 3: Feature Engineering ────────────────────────────────────

# Combine for consistent processing
train_len = len(train)
target = train["Transported"].astype(int)
test_ids = test["PassengerId"]

combined = pd.concat(
    [train.drop("Transported", axis=1), test], ignore_index=True
)

# Parse Cabin into Deck / CabinNum / Side
cabin_split = combined["Cabin"].str.split("/", expand=True)
combined["Deck"] = cabin_split[0] if cabin_split is not None else np.nan
combined["CabinNum"] = pd.to_numeric(cabin_split[1], errors="coerce") if cabin_split is not None else np.nan
combined["Side"] = cabin_split[2] if cabin_split is not None else np.nan

# Total spending
combined["TotalSpend"] = combined[spend_cols].sum(axis=1)

# No spending flag — people who spent nothing
combined["NoSpend"] = (combined["TotalSpend"] == 0).astype(int)

# Group size from PassengerId (format: GGGG_PP)
combined["GroupId"] = combined["PassengerId"].str.split("_").str[0]
group_sizes = combined["GroupId"].value_counts()
combined["GroupSize"] = combined["GroupId"].map(group_sizes)

# Is solo traveler
combined["IsSolo"] = (combined["GroupSize"] == 1).astype(int)

# Age bins
combined["AgeBin"] = pd.cut(
    combined["Age"],
    bins=[0, 12, 18, 30, 50, 100],
    labels=[0, 1, 2, 3, 4]
)

print("\n── New Features ──")
print(combined[["Deck", "Side", "TotalSpend", "NoSpend", "GroupSize", "IsSolo"]].head())

# ── Step 4: Preprocessing ─────────────────────────────────────────

# Drop columns we won't use
drop_cols = ["PassengerId", "Cabin", "Name", "GroupId"]
combined.drop(drop_cols, axis=1, inplace=True)

# Fill missing numeric values with median
numeric_cols = combined.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    combined[col].fillna(combined[col].median(), inplace=True)

# Fill missing categorical values with mode
cat_cols = combined.select_dtypes(include=["object", "category"]).columns
for col in cat_cols:
    combined[col].fillna(combined[col].mode()[0], inplace=True)

# Label encode categoricals
label_encoders = {}
for col in cat_cols:
    le = LabelEncoder()
    combined[col] = le.fit_transform(combined[col].astype(str))
    label_encoders[col] = le

# Convert AgeBin to numeric
combined["AgeBin"] = combined["AgeBin"].astype(float).fillna(2)

# Ensure all columns are numeric
print(f"\n── Final Feature Set: {combined.shape[1]} columns ──")
print(combined.dtypes)

# Split back
X_train = combined.iloc[:train_len]
X_test = combined.iloc[train_len:]
y_train = target

print(f"\nTraining: {X_train.shape}")
print(f"Test:     {X_test.shape}")

# ── Step 5: XGBoost Model ─────────────────────────────────────────

xgb_model = xgb.XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    random_state=42,
    eval_metric="logloss",
    use_label_encoder=False
)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
xgb_scores = cross_val_score(
    xgb_model, X_train, y_train, cv=skf, scoring="accuracy"
)

print(f"\n── XGBoost ──")
print(f"CV scores: {xgb_scores.round(4)}")
print(f"Mean:      {xgb_scores.mean():.4f} (+/- {xgb_scores.std():.4f})")

# Fit on full training set
xgb_model.fit(X_train, y_train)
xgb_proba = xgb_model.predict_proba(X_test)[:, 1]

# ── Step 6: LightGBM Model ────────────────────────────────────────

lgb_model = lgb.LGBMClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=3,
    random_state=42,
    verbose=-1
)

lgb_scores = cross_val_score(
    lgb_model, X_train, y_train, cv=skf, scoring="accuracy"
)

print(f"\n── LightGBM ──")
print(f"CV scores: {lgb_scores.round(4)}")
print(f"Mean:      {lgb_scores.mean():.4f} (+/- {lgb_scores.std():.4f})")

# Fit on full training set
lgb_model.fit(X_train, y_train)
lgb_proba = lgb_model.predict_proba(X_test)[:, 1]

# ── Step 7: Ensemble ───────────────────────────────────────────────

# Average probabilities from both models
ensemble_proba = (xgb_proba + lgb_proba) / 2
ensemble_pred = (ensemble_proba >= 0.5).astype(bool)

print(f"\n── Ensemble ──")
print(f"XGBoost mean CV:  {xgb_scores.mean():.4f}")
print(f"LightGBM mean CV: {lgb_scores.mean():.4f}")
print(f"Predictions: {ensemble_pred.sum()} Transported, "
      f"{len(ensemble_pred) - ensemble_pred.sum()} Not Transported")

# ── Step 8: Submit ─────────────────────────────────────────────────

submission = pd.DataFrame({
    "PassengerId": test_ids,
    "Transported": ensemble_pred
})

submission.to_csv("submission.csv", index=False)
print(f"\n── Submission Created ──")
print(f"File: submission.csv")
print(f"Shape: {submission.shape}")
print(submission.head())

print("\nUpload to https://www.kaggle.com/competitions/spaceship-titanic/submit")
print("You now have TWO competition projects in your portfolio!")
