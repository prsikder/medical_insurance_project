import pandas as pd
import numpy as np
import pickle
import warnings
import matplotlib.pyplot as plt

from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

df = pd. read_csv("insurance.csv")
print(df)
X = df.drop("charges", axis=1)
y = df["charges"]

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Features: {list(X.columns)}")

numerical_features = X.select_dtypes(include = ['int64','float64']).columns
categorical_features = X.select_dtypes(include = ['object']).columns

num_imputer = SimpleImputer(strategy="median")
cat_imputer = SimpleImputer(strategy="most_frequent")

X[numerical_features] = num_imputer.fit_transform(X[numerical_features])
X[categorical_features] = cat_imputer.fit_transform(X[categorical_features])

Q1 = df["charges"].quantile(0.25)
Q3 = df["charges"].quantile(0.75)
IQR = Q3 - Q1
outliers = df[(df["charges"] < Q1 - 1.5 * IQR) | (df["charges"] > Q3 + 1.5 * IQR)]

#Smoker Risk Indicator
df["smoker_risk"] = df["smoker"].map({"yes": 1, "no": 0})

#Obesity Risk Indicator
df["obesity_risk"] = (df["bmi"] >= 30).astype(int)

#Large Family Indicator
df["large_family"] = (df["children"] >= 3).astype(int)

numeric_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_pipeline = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(drop="first"))
])
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
rf_base = RandomForestRegressor(
    n_estimators=200,
    random_state=42,
    n_jobs=-1
)

base_pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("model", rf_base)
])

base_pipeline.fit(X_train, y_train)
cv_scores = cross_val_score(
    base_pipeline,
    X_train,
    y_train,
    cv=5,
    scoring="r2"
)
param_grid = {
    "model__n_estimators": [100, 200, 300],
    "model__max_depth": [None, 10, 20, 30],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4]
}
total_combinations = np.prod([len(v) for v in param_grid.values()])

grid_search = GridSearchCV(
    estimator=base_pipeline,
    param_grid=param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

print(f"Model Type: Random Forest Regressor (Optimized)")
print(f"Best CV R² Score: {grid_search.best_score_:.4f}")
print(f"Total models evaluated: {len(grid_search.cv_results_['params'])}")
y_test_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_test_pred)
mse = mean_squared_error(y_test, y_test_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_test_pred)
results_df = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_test_pred,
    "Residuals": y_test - y_test_pred
})
model_file = "medical_insurance_model.pkl"
with open(model_file, "wb") as f:
    pickle.dump(best_model, f)

print(f"Model saved as: {model_file}")