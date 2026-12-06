import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler

SEED = 42
np.random.seed(SEED)
pd.set_option('display.width', 120)

# 1. Load the data and split it before anything is fitted
df = pd.read_csv('data/insurance.csv')
print("=== 1. Data ===")
print("Rows, columns:", df.shape)
print(df.head())
print("\nMissing values per column:")
print(df.isna().sum())

X = df.drop(columns='charges')
y = df['charges']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
print("\nX_train:", X_train.shape, "X_test:", X_test.shape)

# 2. One ColumnTransformer: numeric and categorical columns each get their own small Pipeline
NUMERIC = ['age', 'bmi', 'children']
CATEGORICAL = ['sex', 'smoker', 'region']

numeric_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='median')),
    ('scale', StandardScaler()),
])
categorical_pipe = Pipeline([
    ('impute', SimpleImputer(strategy='most_frequent')),
    ('onehot', OneHotEncoder(handle_unknown='ignore')),
])
preprocess = ColumnTransformer([
    ('num', numeric_pipe, NUMERIC),
    ('cat', categorical_pipe, CATEGORICAL),
])

# 3. Three models, each one object that starts from the raw X (cross-validation clones them, so nothing is fitted here)
models = {
    'Baseline (mean)': DummyRegressor(strategy='mean'),
    'Linear regression': Pipeline([
        ('preprocess', preprocess),
        ('model', LinearRegression()),
    ]),
    'Poly(2) + Ridge(1.0)': Pipeline([
        ('preprocess', preprocess),
        ('poly', PolynomialFeatures(degree=2, include_bias=False)),
        ('model', Ridge(alpha=1.0, random_state=SEED)),
    ]),
}

# 4. The same KFold object for every model, training data only, RMSE turned back into positive dollars
cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

rows = []
for name, model in models.items():
    scores = cross_validate(model, X_train, y_train, cv=cv,
                            scoring='neg_root_mean_squared_error', return_train_score=True)
    train_rmse = -scores['train_score']
    val_rmse = -scores['test_score']
    rows.append({'model': name, 'train_rmse': train_rmse.mean(),
                 'val_rmse': val_rmse.mean(), 'val_std': val_rmse.std()})

# 5. Tune the whole Pipeline of model (c) with the same cv and scoring
param_grid = {
    'poly__degree': [1, 2, 3],
    'model__alpha': [0.1, 1.0, 10.0, 100.0, 1000.0],
}
n_fits = len(param_grid['poly__degree']) * len(param_grid['model__alpha']) * cv.get_n_splits() + 1
grid = GridSearchCV(models['Poly(2) + Ridge(1.0)'], param_grid, cv=cv,
                    scoring='neg_root_mean_squared_error', n_jobs=-1, return_train_score=True)
grid.fit(X_train, y_train)

best = grid.best_index_
best_cv_rmse = -grid.best_score_
rows.append({'model': 'Tuned poly + Ridge', 'train_rmse': -grid.cv_results_['mean_train_score'][best],
             'val_rmse': best_cv_rmse, 'val_std': grid.cv_results_['std_test_score'][best]})
results = pd.DataFrame(rows).set_index('model')

print("\n=== 4-5. Cross-validation on the training data (5 folds, RMSE in $) ===")
for name, r in results.iterrows():
    print(f"{name:22s} train {r['train_rmse']:10,.2f}   validation {r['val_rmse']:10,.2f} +/- {r['val_std']:8,.2f}")

alphas = param_grid['model__alpha']
best_alpha = grid.best_params_['model__alpha']
print("\nGrid:", param_grid)
print(f"Fits: {n_fits} ({n_fits - 1} + 1 refit)")
print("Best params:", grid.best_params_)
print(f"Best CV RMSE: ${best_cv_rmse:,.2f}")
print("Best alpha on the edge of the grid:", best_alpha in (min(alphas), max(alphas)))

# 6. Look inside the tuned pipeline: 11 features after preprocessing, and the scaler only saw X_train
final_model = grid.best_estimator_
fitted_preprocess = final_model.named_steps['preprocess']
feature_names = fitted_preprocess.get_feature_names_out()
print("\n=== 6. Fitted preprocessor and leakage check ===")
print("Features after preprocessing:", len(feature_names))
print(list(feature_names))

scaler = fitted_preprocess.named_transformers_['num'].named_steps['scale']
print(f"age mean learned by the scaler: {scaler.mean_[0]:.4f}")
print(f"age mean in X_train:            {X_train['age'].mean():.4f}")
print(f"age mean in the full data:      {X['age'].mean():.4f}")

# 7. The final model is picked from the CV results only, then the test set is opened once
chosen = results['val_rmse'].idxmin()
print("\n=== 7. Test set ===")
print("Chosen from CV:", chosen)
test_pred = final_model.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test, test_pred))
print(f"Test RMSE: ${test_rmse:,.2f}")  # used once

# 8. Out-of-fold errors on the training data, split by smoker
oof_pred = cross_val_predict(final_model, X_train, y_train, cv=cv)
errors = X_train.copy()
errors['actual'] = y_train
errors['predicted'] = oof_pred
errors['residual'] = errors['actual'] - errors['predicted']
errors['abs_error'] = errors['residual'].abs()

print("\n=== 8. Out-of-fold errors by smoker ===")
print(errors[['smoker', 'actual', 'predicted', 'residual', 'abs_error']].head().round(2))
segment = errors.groupby('smoker').agg(n=('residual', 'size'), mae=('abs_error', 'mean'), bias=('residual', 'mean'),
                                       avg_charges=('actual', 'mean'))
print(segment.round(2))
print(f"All training rows: n={len(errors)}  mae={errors['abs_error'].mean():,.2f}  bias={errors['residual'].mean():,.2f}")

# 9. Save the tuned pipeline and its metrics, then reload it and compare predictions
run_dir = Path('runs/insurance_tuned')
run_dir.mkdir(parents=True, exist_ok=True)
joblib.dump(final_model, run_dir / 'model.joblib')

metrics = {
    'test_rmse': float(test_rmse),
    'best_cv_rmse': float(best_cv_rmse),
    'best_params': grid.best_params_,
    'seed': SEED,
    'sklearn_version': sklearn.__version__,
}
with open(run_dir / 'metrics.json', 'w') as f:
    json.dump(metrics, f, indent=2)

reloaded = joblib.load(run_dir / 'model.joblib')
print("\n=== 9. Saved run ===")
print("Saved:", run_dir / 'model.joblib', "and", run_dir / 'metrics.json')
print("Identical predictions:", np.array_equal(reloaded.predict(X_test), test_pred))
print(f"Headline: best CV RMSE {best_cv_rmse:,.2f} | test RMSE {test_rmse:,.2f} | best params {grid.best_params_}")
