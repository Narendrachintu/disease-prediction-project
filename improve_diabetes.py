
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


# Project paths
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "cleaned"
MODELS = ROOT / "models"

MODELS.mkdir(exist_ok=True)


# Load dataset
print("Loading Diabetes Dataset...")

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


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Preprocessing
numeric = X.select_dtypes(
    include="number"
).columns.tolist()

categorical = [
    c for c in X.columns if c not in numeric
]

preprocessor = ColumnTransformer([

    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric),

    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical)

])


# Models to compare
models = {

    "Balanced Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "Custom Weighted Random Forest": RandomForestClassifier(
        n_estimators=200,
        class_weight={
            "NO": 1,
            ">30": 2,
            "<30": 4
        },
        random_state=42,
        n_jobs=-1
    ),

    "Balanced Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}


results = []

best_model = None
best_score = -1
best_name = ""


# Train and evaluate
for name, model in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    accuracy = accuracy_score(
        y_test, predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    report = classification_report(
        y_test,
        predictions,
        output_dict=True,
        zero_division=0
    )

    minority_recall = report["<30"]["recall"]

    print("Accuracy:", round(accuracy, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("<30 Recall:", round(minority_recall, 4))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Macro_F1": macro_f1,
        "Less_than_30_Recall": minority_recall
    })

    # Select using macro F1
    if macro_f1 > best_score:
        best_score = macro_f1
        best_model = pipeline
        best_name = name


# Display comparison
results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    ROOT / "diabetes_model_comparison.csv",
    index=False
)


# Save the best model
print("\nBest model:", best_name)
print("Best Macro F1:", best_score)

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

}, MODELS / "Diabetes_ImprovedModel.joblib")

print("\nImproved model saved successfully!")
