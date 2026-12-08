
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
)

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "cleaned" / "kidney_clean.csv"


def main():
    # 1. Load dataset
    if not DATA_PATH.exists():
        print("Dataset not found:", DATA_PATH)
        return

    df = pd.read_csv(DATA_PATH)
    df = df.dropna(subset=["affected"]).copy()

    # 2. Select Group C features
    excluded = [
        "affected", "class", "stage", "grf",
        "htn", "dm", "cad",
        "bp limit", "al", "rbc", "pc",
        "pcc", "ba", "appet", "pe", "ane",
    ]

    X = df.drop(columns=excluded, errors="ignore")
    y = df["affected"].astype(int)

    print("Features used:")
    print(X.columns.tolist())

    print("\nTarget distribution:")
    print(y.value_counts().sort_index())

    # 3. Split data before fitting preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # 4. Prepare numeric and categorical features
    numeric_cols = X_train.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_cols = X_train.select_dtypes(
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

    # 5. Build the model
    model = Pipeline([
        ("preprocessing", preprocessing),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
        )),
    ])

    # 6. Train only on training data
    model.fit(X_train, y_train)

    # 7. Predict unseen test records
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    # 8. Evaluate performance
    print("\n" + "=" * 45)
    print("KIDNEY MODEL TEST RESULTS")
    print("=" * 45)

    print(f"Accuracy:  {accuracy_score(y_test, predictions):.3f}")
    print(
        f"Precision: {precision_score(y_test, predictions, zero_division=0):.3f}"
    )
    print(
        f"Recall:    {recall_score(y_test, predictions, zero_division=0):.3f}"
    )
    print(f"F1-score:  {f1_score(y_test, predictions, zero_division=0):.3f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, probabilities):.3f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))

    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Not affected (0)", "Affected (1)"],
            zero_division=0,
        )
    )

    # 9. Save the test results
    results = pd.DataFrame({
        "actual": y_test.to_numpy(),
        "predicted": predictions,
        "probability_affected": probabilities,
    })

    output_path = PROJECT_DIR / "kidney_test_predictions.csv"
    results.to_csv(output_path, index=False)

    print("\nTest predictions saved to:", output_path)


if __name__ == "__main__":
    main()
