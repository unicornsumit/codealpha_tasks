# Task 1: Credit Scoring Model

## Objective
Predict an individual's creditworthiness (good vs. bad credit risk) from past financial data.

## Dataset
**UCI Statlog (German Credit Data)** — 1000 loan applicants, 20 raw attributes
covering checking/savings account status, credit history, credit amount, loan
duration, employment length, installment rate, property, housing, job, age, etc.
Target: `1 = Good credit`, `0 = Bad credit` (remapped from the original 1/2 coding).

Class balance: 700 good / 300 bad (imbalanced — handled with `class_weight="balanced"`).

## Feature engineering
On top of the raw attributes, five engineered features are added from the
applicant's financial history:
- `credit_per_month` — credit amount ÷ loan duration (monthly repayment burden)
- `debt_burden_score` — credit amount weighted by installment rate (% of income)
- `age_group` — binned age (`<=25, 26-35, 36-45, 46-55, 56+`)
- `is_long_high_amount` — flag for above-median duration **and** above-median amount
- `has_both_accounts` — flag for having both a checking and a savings account (stability proxy)

## Algorithms
- Logistic Regression
- Decision Tree
- Random Forest

All three are wrapped in a single `sklearn.Pipeline` with a `ColumnTransformer`
that scales numeric features and one-hot encodes categorical ones — so the
saved model file includes preprocessing, not just the raw classifier.

## Evaluation
Accuracy, Precision, Recall, F1-score, ROC-AUC — computed for both classes,
with particular attention to **Recall on "Bad Credit"**: for a lender, failing
to catch an actual bad-credit applicant (false negative) is the costlier
mistake, more than an overly cautious rejection of a good applicant.

## How to run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib
python credit_scoring.py
```

## Folder structure
```
credit_scoring/
├── credit_scoring.py          # main script (run this)
├── credit_scoring.ipynb       # notebook version (for submission/demo)
├── data/
│   └── german_credit.csv      # UCI German Credit raw data
├── models/
│   └── best_credit_model.pkl  # full pipeline (preprocessing + best model)
├── outputs/                   # metrics CSV, confusion matrices, ROC curves, feature importance
└── README.md
```

## Results summary (test set, 200 held-out applicants)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| **Random Forest** | 0.735 | 0.800 | 0.829 | 0.814 | **0.775** |
| Logistic Regression | 0.685 | 0.835 | 0.686 | 0.753 | 0.757 |
| Decision Tree | 0.610 | 0.792 | 0.600 | 0.683 | 0.604 |

Random Forest is the best overall model by ROC-AUC. Full metrics per model are
in `outputs/model_results.csv`; feature importances are in
`outputs/feature_importance.csv` / `.png`.

## Notes for the report / viva
- **Why `class_weight="balanced"`?** The dataset has 700 good vs. 300 bad
  applicants. Without correcting for this, models tend to just predict
  "good" most of the time and look falsely accurate.
- **Why ROC-AUC as the primary metric, not accuracy?** With imbalanced
  classes, a naive "always predict good" model gets 70% accuracy while being
  useless. ROC-AUC measures how well the model ranks risky vs. safe
  applicants regardless of class balance.
- **Why one-hot encode instead of label encode categoricals?** Most of the
  categorical fields (purpose, housing, property, etc.) have no natural
  order, so label encoding would falsely imply one category is
  "greater than" another. One-hot avoids that.
- **Top predictive features** (see `feature_importance.png`) are typically
  checking account status, credit amount, duration, and credit history —
  consistent with how real credit scoring works.
