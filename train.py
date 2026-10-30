import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

MODEL_PATH = Path(__file__).parent / "house_price_model.joblib"

# ---------- Données ----------
df = fetch_california_housing(as_frame=True).frame
X = df.drop(columns="MedHouseVal")
y = df["MedHouseVal"]
FEATURES = list(X.columns)

# ---------- Split 70 / 15 / 15 ----------
X_train, X_tmp, y_train, y_tmp = train_test_split(X, y, test_size=0.30, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=42)
print("Tailles :", len(X_train), len(X_val), len(X_test))

# ---------- Prétraitement ----------
log_cols = ["Population", "AveRooms", "AveBedrms", "AveOccup"]
other_cols = [c for c in FEATURES if c not in log_cols]

def make_preprocessor():
    log_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("log", FunctionTransformer(np.log1p)),
        ("sc", StandardScaler()),
    ])
    num_pipe = Pipeline([
        ("imp", SimpleImputer(strategy="median")),
        ("sc", StandardScaler()),
    ])
    return ColumnTransformer([("log", log_pipe, log_cols), ("num", num_pipe, other_cols)])

def evaluate(pipe, X_, y_):
    pred = pipe.predict(X_)
    return {"RMSE": np.sqrt(mean_squared_error(y_, pred)),
            "MAE": mean_absolute_error(y_, pred),
            "R2": r2_score(y_, pred)}

# ---------- Comparaison sur la validation ----------
models = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42),
    "HistGradientBoosting": HistGradientBoostingRegressor(random_state=42),
    "XGBoost": XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6,
                            subsample=0.8, colsample_bytree=0.8,
                            n_jobs=-1, random_state=42),
}
results = {}
for name, model in models.items():
    pipe = Pipeline([("prep", make_preprocessor()), ("model", model)])
    pipe.fit(X_train, y_train)
    results[name] = evaluate(pipe, X_val, y_val)

print("\nComparaison (validation) :")
print(pd.DataFrame(results).T.sort_values("RMSE"))

# ---------- Choix du meilleur modèle (RMSE validation) ----------
best_name = min(results, key=lambda k: results[k]["RMSE"])
print("\nMeilleur modèle sur la validation :", best_name)

# ---------- Grilles d'hyperparamètres ----------
param_grids = {
    "HistGradientBoosting": {
        "model__learning_rate": [0.03, 0.05, 0.1, 0.2],
        "model__max_iter": [200, 400, 600],
        "model__max_leaf_nodes": [15, 31, 63],
        "model__min_samples_leaf": [10, 20, 40],
    },
    "XGBoost": {
        "model__n_estimators": [300, 500, 800],
        "model__learning_rate": [0.03, 0.05, 0.1],
        "model__max_depth": [4, 6, 8],
        "model__subsample": [0.7, 0.8, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 1.0],
        "model__min_child_weight": [1, 5, 10],
    },
    "RandomForest": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [None, 15, 25],
        "model__min_samples_leaf": [1, 3, 5],
    },
    "Ridge": {"model__alpha": [0.1, 1.0, 10.0, 100.0]},
    "LinearRegression": {},
}

# ---------- Optimisation (CV sur le train uniquement) ----------
base_pipe = Pipeline([("prep", make_preprocessor()), ("model", models[best_name])])

if param_grids[best_name]:
    search = RandomizedSearchCV(
        base_pipe, param_grids[best_name], n_iter=20, cv=5,
        scoring="neg_root_mean_squared_error", random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    print("Meilleurs paramètres :", search.best_params_)
    final_pipe = search.best_estimator_
else:
    base_pipe.fit(X_train, y_train)
    final_pipe = base_pipe

print("Validation (modèle optimisé) :", evaluate(final_pipe, X_val, y_val))

# ---------- Réentraînement train+val puis test (une seule fois) ----------
final_pipe.fit(pd.concat([X_train, X_val]), pd.concat([y_train, y_val]))
print("\nTEST :", evaluate(final_pipe, X_test, y_test))

joblib.dump({"pipeline": final_pipe, "features": FEATURES, "model_name": best_name}, MODEL_PATH)
print("Modèle sauvegardé :", MODEL_PATH)