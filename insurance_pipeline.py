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
