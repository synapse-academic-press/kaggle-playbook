# The Kaggle Playbook — Companion Code

Code examples from **The Kaggle Playbook: A Visual Beginner's Guide to Your First Competition, First Machine Learning Project, and First Portfolio Win**.

Published by Synapse Academic Press

## Structure

```
code/
├── ch06-titanic/           # Chapter 6: Titanic Walkthrough
│   ├── titanic_walkthrough.py
│   └── README.md
├── ch13-spaceship-titanic/  # Chapter 13: Spaceship Titanic
│   ├── spaceship_titanic.py
│   └── README.md
├── utils/                   # Shared utility functions
│   └── kaggle_helpers.py
├── requirements.txt
├── .gitignore
└── README.md               # This file
```

## Getting Started

### Option 1: Run on Kaggle (Recommended)

1. Go to [kaggle.com](https://www.kaggle.com) and create an account
2. Open a new Notebook
3. Copy the code from any chapter folder into notebook cells
4. The data loads automatically from the competition

### Option 2: Run Locally

```bash
pip install -r requirements.txt
```

Download competition data from Kaggle:
- Titanic: https://www.kaggle.com/competitions/titanic/data
- Spaceship Titanic: https://www.kaggle.com/competitions/spaceship-titanic/data

Place CSV files in the respective chapter folder, then run:

```bash
python ch06-titanic/titanic_walkthrough.py
python ch13-spaceship-titanic/spaceship_titanic.py
```

## Requirements

- Python 3.8+
- See `requirements.txt` for packages

## License

Code is provided for educational purposes as a companion to The Kaggle Playbook.
All code is original and may be freely used for learning and personal projects.
