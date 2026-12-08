
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ======================================
# PROJECT PATHS
# ======================================

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "cleaned"
MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)


# ======================================
# COMMON PREPROCESSING FUNCTION
# ======================================

def create_pipeline(X, model):

    numeric = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical = [
        c for c in X.columns if c not in numeric
    ]

    preprocessing = ColumnTransformer([

        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ]), categorical)

    ])

    return Pipeline([
        ("preprocessor", preprocessing),
        ("model", model)
    ])


# ======================================
# 1. DIABETES READMISSION CLASSIFICATION
# ======================================

def train_diabetes():

    print("\n================================")
    print("DIABETES READMISSION MODEL")
    print("================================")

    df = pd.read_csv(
        DATA / "diabetes_readmission_clean.csv",
        low_memory=False
    )

    df = df.dropna(subset=["readmitted"])

    y = df["readmitted"].astype(str).str.strip()

    X = df.drop(
        columns=[
            "readmitted",
            "encounter_id",
            "patient_nbr"
        ],
        errors="ignore"
    )

    X = X.replace(
        ["?", " ?", "Unknown/Invalid"],
        np.nan
    )

    X = X.dropna(axis=1, how="all")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    best_model = None
    best_score = -1
    best_name = ""

    for name, model in models.items():

        print("\nTraining:", name)

        pipeline = create_pipeline(X_train, model)

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        accuracy = accuracy_score(
            y_test, predictions
        )

        score = f1_score(
            y_test,
            predictions,
            average="macro"
        )

        print("Accuracy:", accuracy)
        print("Macro F1:", score)

        if score > best_score:

            best_score = score
            best_model = pipeline
            best_name = name

    predictions = best_model.predict(X_test)

    print("\nBest Diabetes Model:", best_name)

    print("\nClassification Report:")

    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    joblib.dump({

        "pipeline": best_model,
        "task_type": "classification",
        "target": "readmitted",
        "model_name": best_name,

        "classes": [
            str(x) for x in
            best_model.named_steps["model"].classes_
        ],

        "feature_names": X.columns.tolist()

    }, MODELS / "Diabetes_BestModel.joblib")

    print("\nDiabetes model saved successfully!")


# ======================================
# 2. PARKINSON'S UPDRS REGRESSION
# ======================================

def train_parkinsons():

    print("\n================================")
    print("PARKINSON'S UPDRS MODEL")
    print("================================")

    df = pd.read_csv(
        DATA / "parkinsons_clean.csv"
    )

    target = "total_UPDRS"

    y = df[target]

    # Exclude target, subject ID and motor_UPDRS.
    X = df.drop(
        columns=[
            "total_UPDRS",
            "subject#",
            "motor_UPDRS"
        ],
        errors="ignore"
    )

    # Keep each subject in only one split.
    groups = df["subject#"]

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups=groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    # ----------------------------------
    # BASELINE EVALUATION
    # ----------------------------------

    print("\nBASELINE EVALUATION")

    baseline = np.full(
        len(y_test),
        y_train.mean()
    )

    baseline_mae = mean_absolute_error(
        y_test,
        baseline
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(y_test, baseline)
    )

    baseline_r2 = r2_score(
        y_test,
        baseline
    )

    print("Baseline MAE:", baseline_mae)
    print("Baseline RMSE:", baseline_rmse)
    print("Baseline R2:", baseline_r2)

    print(
        "\nTraining subjects:",
        groups.iloc[train_idx].nunique()
    )

    print(
        "Testing subjects:",
        groups.iloc[test_idx].nunique()
    )

    print("Training target mean:", y_train.mean())
    print("Testing target mean:", y_test.mean())

    # ----------------------------------
    # TRAIN REGRESSION MODELS
    # ----------------------------------

    models = {

        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        )
    }

    best_model = None
    best_mae = float("inf")
    best_name = ""

    for name, model in models.items():

        print("\nTraining:", name)

        pipeline = create_pipeline(
            X_train,
            model
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        mae = mean_absolute_error(
            y_test, predictions
        )

        rmse = np.sqrt(
            mean_squared_error(y_test, predictions)
        )

        r2 = r2_score(
            y_test, predictions
        )

        print("MAE:", mae)
        print("RMSE:", rmse)
        print("R2:", r2)

        if mae < best_mae:

            best_mae = mae
            best_model = pipeline
            best_name = name

    # ----------------------------------
    # FINAL MODEL EVALUATION
    # ----------------------------------

    predictions = best_model.predict(X_test)

    print("\nBest Parkinson's Model:", best_name)

    print(
        "Final MAE:",
        mean_absolute_error(y_test, predictions)
    )

    print(
        "Final RMSE:",
        np.sqrt(mean_squared_error(y_test, predictions))
    )

    print(
        "Final R2:",
        r2_score(y_test, predictions)
    )

    # ----------------------------------
    # SAVE MODEL
    # ----------------------------------

    joblib.dump({

        "pipeline": best_model,
        "task_type": "regression",
        "target": "total_UPDRS",
        "model_name": best_name,
        "feature_names": X.columns.tolist()

    }, MODELS / "Parkinsons_BestModel.joblib")

    print("\nParkinson's model saved successfully!")


# ======================================
# MAIN FUNCTION
# ======================================

if __name__ == "__main__":

    print("Starting model training...")

    train_diabetes()

    train_parkinsons()

    print("\n================================")
    print("ALL TRAINING COMPLETED!")
    print("================================")
