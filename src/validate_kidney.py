
from pathlib import Path

import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "cleaned" / "kidney_clean.csv"


def make_pipeline(X, model):
    numeric_cols = X.select_dtypes(include="number").columns.tolist()
    categorical_cols = X.select_dtypes(
        exclude="number"
    ).columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessing = ColumnTransformer([
        ("numeric", numeric_pipe, numeric_cols),
        ("categorical", categorical_pipe, categorical_cols),
    ])

    return Pipeline([
        ("preprocessing", preprocessing),
        ("model", model),
    ])


def main():
    if not DATA_PATH.exists():
        print("Dataset not found:", DATA_PATH)
        return

    df = pd.read_csv(DATA_PATH)

    target = "affected"

    if target not in df.columns:
        print("Target column 'affected' was not found.")
        return

    df = df.dropna(subset=[target]).copy()

    # Exclude the target and potentially target-related features.
    excluded = [
        "affected",
        "class",
        "stage",
        "grf",
        "htn",
        "dm",
        "cad",
    ]

    X = df.drop(columns=excluded, errors="ignore")
    y = df[target]

    print("=" * 55)
    print("KIDNEY DATASET VALIDATION")
    print("=" * 55)

    print("\nDataset shape:", df.shape)

    print("\nTarget distribution:")
    print(y.value_counts().sort_index())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nMissing values:")
    print(df.isna().sum().to_string())

    print("\nExcluded columns:")
    print([col for col in excluded if col in df.columns])

    print("\nFeatures used:")
    print(X.columns.tolist())

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "SVM": CalibratedClassifierCV(
            estimator=SVC(),
            cv=3,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        ),
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    results = []

    print("\n--- Five-fold cross-validation ---")

    for name, model in models.items():
        pipeline = make_pipeline(X, model)

        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            error_score="raise",
        )

        row = {"Model": name}

        print(f"\n{name}")

        for metric in scoring:
            values = scores[f"test_{metric}"]
            mean_score = values.mean()
            std_score = values.std()

            print(
                f"{metric}: {mean_score:.3f} "
                f"+/- {std_score:.3f}"
            )

            row[f"{metric.upper()} mean"] = mean_score
            row[f"{metric.upper()} std"] = std_score

        results.append(row)

    output_path = PROJECT_DIR / "kidney_validation_results.csv"
    pd.DataFrame(results).to_csv(output_path, index=False)

    print("\nResults saved to:", output_path)
    print(
        "\nReminder: cross-validation results alone do not prove "
        "performance on new patients."
    )


if __name__ == "__main__":
    main()
