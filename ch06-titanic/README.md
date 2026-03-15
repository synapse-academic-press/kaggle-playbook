# Chapter 6: The Titanic Walkthrough — Start to Submission

Complete code from Chapter 6 of The Kaggle Playbook.

## What This Code Does

1. Loads the Titanic training and test data
2. Explores survival rates by gender, class, and age
3. Handles missing values (Age, Embarked, Cabin)
4. Engineers features: Title extraction, FamilySize, IsAlone, FareBin
5. One-hot encodes categorical variables
6. Trains a Decision Tree baseline
7. Trains a Random Forest (improved model)
8. Generates `submission.csv` for Kaggle upload

## Running on Kaggle

1. Join the Titanic competition: https://www.kaggle.com/competitions/titanic
2. Create a new Notebook from the competition page
3. Copy the code into cells and run

## Running Locally

```bash
# Download data from Kaggle first, place train.csv and test.csv here
python titanic_walkthrough.py
```

Output: `submission.csv` ready for Kaggle upload.
