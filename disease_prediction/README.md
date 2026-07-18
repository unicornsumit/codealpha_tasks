# Task 4: Disease Prediction from Medical Data

## Objective
Predict the possibility of disease from structured patient data using classification models.

## Datasets (UCI ML Repository)
| Dataset | Samples | Features | Target |
|---|---|---|---|
| Breast Cancer (Wisconsin) | 569 | 30 | malignant / benign |
| Heart Disease (Cleveland) | 303 | 13 | disease / no disease |
| Diabetes (Pima Indians) | 768 | 8 | diabetic / not diabetic |

## Algorithms
- Logistic Regression
- Support Vector Machine (SVM, RBF kernel)
- Random Forest
- XGBoost

## Pipeline (per dataset)
1. Load & clean data (missing-value handling for Diabetes, where 0s in
   glucose/blood pressure/skin thickness/insulin/BMI are treated as missing
   and imputed with the median).
2. Stratified 80/20 train-test split.
3. Feature scaling with `StandardScaler`.
4. Train all four models.
5. Evaluate: Accuracy, Precision, Recall, F1-score, ROC-AUC.
6. Save confusion-matrix grid + metric-comparison bar chart per dataset.
7. Persist the best-performing model (`.pkl`) and its scaler.

## How to run
```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib
python disease_prediction.py
```

## Folder structure
```
disease_prediction/
├── disease_prediction.py        # main script (run this)
├── disease_prediction.ipynb     # notebook version (for submission/demo)
├── data/
│   ├── heart.csv
│   └── diabetes.csv             # breast cancer loads directly from sklearn
├── models/                      # best model + scaler per dataset (generated)
├── outputs/                     # metrics CSVs + plots (generated)
└── README.md
```

## Results summary (test set)

| Dataset | Best Model | Accuracy | F1-Score | ROC-AUC |
|---|---|---|---|---|
| Breast Cancer | Logistic Regression / SVM | 0.982 | 0.986 | 0.995 |
| Heart Disease | Random Forest | 0.820 | 0.853 | 0.906 |
| Diabetes | XGBoost | 0.753 | 0.627 | 0.807 |

Full per-model metrics are written to `outputs/all_results_summary.csv`,
and confusion matrices / comparison charts are saved as PNGs in `outputs/`.

## Notes for the report / viva
- **Why scale features?** SVM and Logistic Regression are distance/gradient
  based, so unscaled features (e.g. `chol` in the hundreds vs `oldpeak` < 5)
  would dominate the decision boundary unfairly.
- **Why stratified split?** Keeps the disease/no-disease ratio consistent
  between train and test sets, which matters more the smaller the dataset
  (Heart Disease and Diabetes are small).
- **Why multiple metrics, not just accuracy?** In medical prediction, missing
  a true disease case (false negative) is worse than a false alarm, so
  Recall and ROC-AUC matter as much as Accuracy — this is called out
  explicitly in the classification reports for each model.
- **Diabetes has the weakest scores** because the Pima dataset is smaller,
  noisier, and has real class imbalance (more non-diabetic cases) — worth
  mentioning if asked why not all datasets score equally well.
