# Insurance charges: feature-engineering pipeline with cross-validated comparison

Course 3, Assignment 8. A leakage-safe scikit-learn pipeline that estimates yearly medical charges (US $) from age, sex, BMI, children, smoker and region, compared with a mean baseline through 5-fold cross-validation, tuned with GridSearchCV and tested once.

## How to run

From inside this folder:

```
python insurance_pipeline.py
```

It reads `data/insurance.csv` and writes `runs/insurance_tuned/model.joblib` and `runs/insurance_tuned/metrics.json`. Run with Python 3.13 and scikit-learn 1.9.1.

## Data and split

- `data/insurance.csv`: the public copy from stedy/Machine-Learning-with-R-datasets, 1,338 rows, no missing values.
- Target: `charges`. Features: `age`, `bmi`, `children`, `sex`, `smoker`, `region`.
- `train_test_split(test_size=0.2, random_state=42)` before anything is fitted: X_train (1070, 6), X_test (268, 6).

## Preprocessing

One ColumnTransformer inside every model Pipeline:

- `age`, `bmi`, `children`: SimpleImputer (median), then StandardScaler
- `sex`, `smoker`, `region`: SimpleImputer (most_frequent), then OneHotEncoder (handle_unknown='ignore')

The fitted preprocessor outputs 11 features: 3 numeric, 2 for sex, 2 for smoker and 4 for region.

## Results

5-fold cross-validation on the training data with one `KFold(n_splits=5, shuffle=True, random_state=42)`, RMSE in dollars:

| Model | Train RMSE | Validation RMSE |
|---|---|---|
| (a) DummyRegressor (mean) | 12,012.57 | 12,017.19 ± 361.87 |
| (b) Preprocess + LinearRegression | 6,100.20 | 6,123.35 ± 491.65 |
| (c) Preprocess + PolynomialFeatures(2) + Ridge(alpha=1.0) | 4,760.63 | 4,886.30 ± 560.36 |
| (d) Tuned (c): degree 2, alpha 10 | 4,765.59 | best CV RMSE 4,883.50 ± 561.68 |

**Final test RMSE (tuned pipeline, test set used once): $4,546.39**

## Tuning

The grid searched the whole Pipeline: `poly__degree` = 1, 2, 3 and `model__alpha` = 0.1, 1, 10, 100, 1000, which is 15 combinations × 5 folds + 1 refit = 76 fits. Best params: `{'model__alpha': 10.0, 'poly__degree': 2}`.

The best alpha (10) is not on the edge of the grid: smaller (0.1, 1) and larger (100, 1000) values were also tried and scored worse, so the search did not stop at a boundary.

## Conclusion

I chose the tuned pipeline (degree-2 polynomial features with Ridge, alpha 10) because it has the lowest validation RMSE, $4,883.50, against $12,017.19 for the mean baseline and $6,123.35 for plain linear regression. The degree-2 features make the big step: with them the validation RMSE falls from $6,123.35 (linear) to $4,886.30 even before tuning. Tuning moved alpha from 1 to 10 and lowered the CV RMSE by less than $3 (4,886.30 to 4,883.50), which is tiny next to the ±$561.68 spread across folds, so models (c) and (d) are practically equal. The gap between train and validation RMSE is small (4,765.59 vs 4,883.50), so the model is not clearly overfitting. The test RMSE of $4,546.39 is within one standard deviation of the CV estimate (4,883.50 ± 561.68), so the CV result held up on new data.

## Leakage check

For the tuned `best_estimator_`, the mean of `age` learned by the StandardScaler is 39.3570, the same as the mean of `age` in X_train (39.3570), while the mean over the full data is 39.2070. This proves the scaler was fitted on the training rows only, so the test rows did not influence the preprocessing.

## Error analysis by smoker

Out-of-fold predictions on the training data (`cross_val_predict` with the same cv), residual = actual - predicted:

| smoker | n | MAE | Bias (mean residual) | Average charges |
|---|---|---|---|---|
| no | 850 | 2,676.56 | -67.87 | 8,578.32 |
| yes | 220 | 4,379.70 | 238.31 | 31,767.01 |
| all | 1,070 | 3,026.74 | -4.92 | |

The model serves smokers worse: their MAE is $4,379.70 against $2,676.56 for non-smokers, and their positive bias (+238.31) means it under-predicts their charges on average, while non-smokers are slightly over-predicted (-67.87). The overall bias of -4.92 hides this split. This matters to the analyst because smokers are the most expensive group (average charges $31,767.01), so under-estimating them means pricing the most expensive customers too low, and with only 220 smokers these segment numbers are also noisier than the non-smoker ones.

## Reproducibility

`SEED = 42` is defined once and used for NumPy, the split, KFold and Ridge. I ran the script twice from a clean start (after deleting `runs/`) and the headline numbers were identical both times: best CV RMSE 4,883.50, test RMSE 4,546.39 and best params `{'model__alpha': 10.0, 'poly__degree': 2}`. The reloaded `model.joblib` gives the same test predictions as the model in memory (`Identical predictions: True`). `metrics.json` holds `test_rmse`, `best_cv_rmse`, `best_params`, `seed` and `sklearn_version`.

## AI use

An AI assistant helped write and review the code; every number in this README is copied from the script's output, and the script's own checks (11 features, matching age means, identical reloaded predictions) were confirmed again on a second run.
