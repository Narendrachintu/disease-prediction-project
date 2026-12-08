
from pathlib import Path
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "cleaned" / "kidney_clean.csv"


def build_pipeline(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    categorical = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical),
    ])

    return Pipeline([
        ("preprocessing", prep),
        ("model", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        )),
    ])


def main():
    df = pd.read_csv(DATA_PATH).dropna(subset=["affected"])
    y = df["affected"]

    excluded = ["affected", "grf", "htn", "dm", "cad"]
    X_all = df.drop(columns=excluded, errors="ignore")

    groups = {
        "A - Current features": X_all,
        "B - Without bp limit, al, rbc, pc": X_all.drop(
            columns=["bp limit", "al", "rbc", "pc"],
            errors="ignore",
        ),
        "C - Basic measurements": X_all.drop(
            columns=[
                "bp limit", "al", "rbc", "pc",
                "pcc", "ba", "appet", "pe", "ane",
            ],
            errors="ignore",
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

    for group_name, X in groups.items():
        model = build_pipeline(X)
        scores = cross_validate(
            model, X, y, cv=cv, scoring=scoring
        )

        row = {"Feature group": group_name}

        print(f"\n{group_name}")
        print("Features:", X.columns.tolist())

        for metric in scoring:
            mean = scores[f"test_{metric}"].mean()
            std = scores[f"test_{metric}"].std()
            row[metric.upper()] = mean
            print(f"{metric}: {mean:.3f} +/- {std:.3f}")

        results.append(row)

    output = PROJECT_DIR / "kidney_feature_comparison.csv"
    pd.DataFrame(results).to_csv(output, index=False)
    print("\nSaved results to:", output)


if __name__ == "__main__":
    main()
