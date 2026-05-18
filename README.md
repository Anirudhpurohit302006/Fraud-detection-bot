# Credit Card Fraud Detection Bot
A machine learning project that detects fraudulent credit card transactions using a Random Forest Classifier trained on 284,807 real transactions.

---

## What It Does
This is a prediction bot that takes credit card transaction details as input and predicts whether the transaction is **FRAUD** or **NORMAL**, along with a confidence percentage.

Example output:
```
=== Result ===
FRAUD DETECTED
Confidence: 87.3% likely fraud
```

---

## Dataset
- **Source:** [Kaggle — Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions over 2 days
- **Fraud cases:** 492 (only 0.17% of all transactions)
- **Features:** 30 features — `Time`, `Amount`, and `V1` through `V28`

> **Note on V1–V28:** These features are anonymized by the bank using PCA (Principal Component Analysis) to protect customer privacy. Their exact meaning is confidential. The two interpretable features are `Amount` (transaction value) and `Time` (seconds since first transaction).

---

## Why This Problem Is Hard
Only 0.17% of transactions are fraud. This means a model that predicts "normal" for every single transaction would score **99.83% accuracy** — but catch **zero frauds**.

This is why accuracy is the wrong metric here. This project uses:
- **Recall** — out of all real frauds, how many did we catch?
- **Precision** — out of everything we flagged as fraud, how many were actually fraud?

---

## Model Results
| Metric | Value |
|---|---|
| Algorithm | Random Forest (10 trees) |
| Training rows | 227,845 |
| Testing rows | 56,962 |
| Frauds in test data | 98 |
| Frauds correctly caught | 71 (72% Recall) |
| Precision on fraud | 97% |

**Confusion Matrix:**
```
[[56862     2]    ← Normal transactions (2 wrongly flagged)
 [   27    71]]   ← Fraud transactions  (27 missed, 71 caught)
```

---

## How to Run

### 1. Install dependencies
```bash
pip install pandas numpy scikit-learn
```

### 2. Download the dataset
Download `creditcard.csv` from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and place it in the same folder as `fraud_detector.py`.

### 3. Run the bot
```bash
python fraud_detector.py
```

### 4. Using the bot
When prompted, choose:
- **Option 1** — Test a real transaction from the dataset by entering a row number (0 to 284806)
- **Option 2** — Enter transaction details manually

**To test a known fraud, try these row numbers:**
```
Row 542
Row 3503
Row 6108
```

---

## Project Structure
```
fraud_detection/
├── fraud_detector.py   ← main script (load, train, evaluate, predict)
├── creditcard.csv      ← dataset from Kaggle (not uploaded to GitHub)
└── README.md           ← this file
```

---

## How It Works — Step by Step

| Step | What happens |
|---|---|
| 1. Load data | Reads creditcard.csv into a pandas DataFrame |
| 2. EDA | Checks shape, missing values, fraud vs normal count |
| 3. Split | 80% training, 20% testing using `train_test_split` |
| 4. Train | Random Forest with 10 decision trees learns patterns |
| 5. Evaluate | Checks precision, recall, confusion matrix on test data |
| 6. Predict | User inputs transaction details, bot returns prediction |

---

## What the Bot Can and Cannot Do

**Can:**
- Learn patterns from 284,000 real financial transactions
- Predict fraud or normal for any new transaction
- Show fraud probability as a percentage
- Test against real rows from the dataset to verify accuracy

**Cannot:**
- Explain what V1–V28 mean (bank confidential)
- Guarantee 100% accuracy — no ML model can
- Work on live real-time bank systems
- Detect completely new types of fraud it has never seen patterns of

---

## Key Concepts Used
- `pandas` — loading and exploring the dataset
- `train_test_split` — splitting data so the model is tested on unseen transactions
- `RandomForestClassifier` — ensemble of 10 decision trees that vote on each prediction
- `classification_report` — precision, recall and F1 score evaluation
- `confusion_matrix` — breakdown of correct vs incorrect predictions
- `predict_proba` — gives fraud probability instead of just 0 or 1

---

## Author
Built as a student ML project to understand real-world fraud detection systems and the challenges of imbalanced classification problems.
