# Chapter 13: Your Second Competition — Spaceship Titanic

Complete code from Chapter 13 of The Kaggle Playbook.

## What This Code Does

1. Loads the Spaceship Titanic training and test data
2. Quick EDA: target balance, spending patterns, CryoSleep signal
3. Engineers features: Cabin parsing (Deck/Num/Side), TotalSpend, NoSpend, GroupSize
4. Handles missing values and encodes categoricals
5. Trains XGBoost with Stratified K-Fold validation
6. Trains LightGBM as second model
7. Ensembles predictions (probability averaging)
8. Generates `submission.csv` for Kaggle upload

## Running on Kaggle

1. Join the competition: https://www.kaggle.com/competitions/spaceship-titanic
2. Create a new Notebook from the competition page
3. Copy the code into cells and run

## Running Locally

```bash
# Download data from Kaggle first, place train.csv and test.csv here
python spaceship_titanic.py
```

Output: `submission.csv` ready for Kaggle upload.
