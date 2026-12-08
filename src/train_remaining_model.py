"""
Train the missing models without modifying train_models.py, existing models, or datasets.

Inputs:
  data/cleaned/diabetes_readmission_clean.csv  (target: readmitted)
  data/cleaned/parkinsons_clean.csv            (target: total_UPDRS)

Outputs:
  models/Diabetes_BestModel.joblib
  models/Parkinsons_BestModel.joblib

Parkinson's is trained as UPDRS severity regression, NOT disease diagnosis.
"""

from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier, RandomForestClassifier,
    ExtraTreesRegressor, RandomForestRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    mean_absolute_error, mean_squared_error, r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "cleaned"
MODEL_DIR = ROOT / "models"
RESULTS_FILE = ROOT / "remaining_model_results.csv"
RANDOM_STATE = 42


def load_data(filename):
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]
    if df.empty:
        raise ValueError(f"Dataset is empty: {path}")
    return df


def make_preprocessor(X):
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])


def clean_features(X):
    X = X.copy()
    drop = [
        c for c in X.columns
        if X[c].notna().sum() == 0 or X[c].nunique(dropna=True) <= 1
    ]
    return X.drop(columns=drop, errors="ignore")


def train_diabetes():
    df = load_data("diabetes_readmission_clean.csv")
    target = next((c for c in df.columns if c.lower() == "readmitted"), None)
    if target is None:
        raise ValueError(f"'readmitted' target missing. Columns: {df.columns.tolist()}")

    y_raw = df[target].astype("string").str.strip()
    valid = y_raw.notna() & (y_raw != "")
    df, y_raw = df.loc[valid].copy(), y_raw.loc[valid]

    ids = [
        c for c in df.columns
        if c.lower() in {"encounter_id", "patient_nbr", "patient_id", "id"}
    ]
    X = clean_features(df.drop(columns=[target] + ids, errors="ignore"))
    if X.empty:
        raise ValueError("No usable diabetes predictor columns found.")

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw.astype(str))
    counts = pd.Series(y).value_counts()
    if len(counts) < 2 or counts.min() < 2:
        raise ValueError(f"Need at least two examples in each target class. Counts: {counts.to_dict()}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    candidates = {
        "RandomForest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "ExtraTrees": ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
        ),
        "LogisticRegression": LogisticRegression(
            max_iter=2000, class_weight="balanced"
        ),
    }

    best = None
    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocess", make_preprocessor(X_train)),
            ("model", estimator),
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        macro_f1 = f1_score(y_test, pred, average="macro", zero_division=0)
        if best is None or macro_f1 > best["score"]:
            best = {"score": macro_f1, "name": name, "pipeline": pipe, "pred": pred}

    metrics = {
        "accuracy": float(accuracy_score(y_test, best["pred"])),
        "macro_f1": float(best["score"]),
        "classification_report": classification_report(
            y_test, best["pred"],
            labels=list(range(len(encoder.classes_))),
            target_names=[str(x) for x in encoder.classes_],
            output_dict=True, zero_division=0,
        ),
    }
    bundle = {
        "pipeline": best["pipeline"],
        "features": X.columns.tolist(),
        "classes": encoder.classes_.tolist(),
        "task_type": "classification",
        "target": target,
        "best_model_name": best["name"],
        "metrics": metrics,
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output = MODEL_DIR / "Diabetes_BestModel.joblib"
    joblib.dump(bundle, output)
    print("\nDIABETES READMISSION")
    print("Best model:", best["name"])
    print("Accuracy:", round(metrics["accuracy"], 4))
    print("Macro F1:", round(metrics["macro_f1"], 4))
    print("Classes:", bundle["classes"])
    print("Saved:", output)
    return {
        "task": "Diabetes readmission classification",
        "best_model": best["name"],
        "accuracy": metrics["accuracy"],
        "macro_f1": metrics["macro_f1"],
        "saved_model": str(output.relative_to(ROOT)),
    }


def train_parkinsons():
    df = load_data("parkinsons_clean.csv")
    target = next((c for c in df.columns if c.lower() == "total_updrs"), None)
    if target is None:
        raise ValueError(f"'total_UPDRS' target missing. Columns: {df.columns.tolist()}")

    y = pd.to_numeric(df[target], errors="coerce")
    valid = y.notna()
    df, y = df.loc[valid].copy(), y.loc[valid].astype(float)

    # Avoid ID leakage and avoid using motor_UPDRS to predict total_UPDRS.
    excluded = [
        c for c in df.columns
        if c.lower() in {"subject#", "subject", "subject_id", "id", "motor_updrs"}
    ]
    X = clean_features(df.drop(columns=[target] + excluded, errors="ignore"))
    if X.empty or len(X) < 10:
        raise ValueError("Not enough usable Parkinson's rows/features for regression.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    candidates = {
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "ExtraTreesRegressor": ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "HistGradientBoostingRegressor": HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.08, random_state=RANDOM_STATE
        ),
        "Ridge": Ridge(alpha=1.0),
    }

    best = None
    for name, estimator in candidates.items():
        pipe = Pipeline([
            ("preprocess", make_preprocessor(X_train)),
            ("model", estimator),
        ])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        mae = mean_absolute_error(y_test, pred)
        if best is None or mae < best["mae"]:
            best = {"mae": mae, "name": name, "pipeline": pipe, "pred": pred}

    metrics = {
        "mae": float(best["mae"]),
        "rmse": float(np.sqrt(mean_squared_error(y_test, best["pred"]))),
        "r2": float(r2_score(y_test, best["pred"])),
    }
    bundle = {
        "pipeline": best["pipeline"],
        "features": X.columns.tolist(),
        "classes": None,
        "task_type": "regression",
        "target": target,
        "best_model_name": best["name"],
        "metrics": metrics,
        "prediction_description": "Estimated total_UPDRS severity score; not a disease diagnosis.",
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    output = MODEL_DIR / "Parkinsons_BestModel.joblib"
    joblib.dump(bundle, output)
    print("\nPARKINSON'S UPDRS SEVERITY")
    print("Best model:", best["name"])
    print("MAE:", round(metrics["mae"], 4))
    print("RMSE:", round(metrics["rmse"], 4))
    print("R2:", round(metrics["r2"], 4))
    print("Saved:", output)
    return {
        "task": "Parkinson's UPDRS severity regression",
        "best_model": best["name"],
        **metrics,
        "saved_model": str(output.relative_to(ROOT)),
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    results = []

    # Each task runs independently. One missing/bad dataset will not block the other.
    for function in (train_diabetes, train_parkinsons):
        try:
            results.append(function())
        except Exception as exc:
            print(f"\nTRAINING ERROR in {function.__name__}: {exc}")

    if results:
        pd.DataFrame(results).to_csv(RESULTS_FILE, index=False)
        print("\nTraining summary saved to:", RESULTS_FILE)
    else:
        print("\nNo model was trained. Check the errors and dataset paths/target columns.")


if __name__ == "__main__":
    main()
