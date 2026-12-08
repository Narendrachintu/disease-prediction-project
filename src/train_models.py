from pathlib import Path
import warnings

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data" / "cleaned"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# Set to True to select features inside each pipeline.
USE_FEATURE_SELECTION = True

# Select at most this many input columns. If a dataset has fewer columns,
# all available columns are eligible. This is a starting value, not a guarantee
# that this exact number is optimal.
MAX_SELECTED_FEATURES = 10


def build_pipeline(X_train, model, use_selection=True):
    """Preprocessing and optional feature selection inside the model pipeline."""
    numeric_columns = X_train.select_dtypes(include=["number"]).columns.tolist()
    categorical_columns = X_train.select_dtypes(exclude=["number"]).columns.tolist()

    transformers = []

    if numeric_columns:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("numeric", numeric_pipeline, numeric_columns))

    if categorical_columns:
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical_pipeline, categorical_columns))

    preprocessor = ColumnTransformer(transformers, remainder="drop")

    steps = [("preprocessor", preprocessor)]

    if use_selection:
        # k is based on the number of original columns. One-hot encoding can
        # expand categories, so use "all" when the encoded feature count is small
        # and otherwise choose up to MAX_SELECTED_FEATURES encoded features.
        k = min(MAX_SELECTED_FEATURES, len(X_train.columns))
        steps.append(("feature_selection", SelectKBest(score_func=mutual_info_classif, k=k)))

    steps.append(("model", model))
    return Pipeline(steps)


def train_dataset(name, filename, target, drop_columns=None):
    print(f"\n{'=' * 65}\nTraining dataset: {name}\n{'=' * 65}")

    file_path = DATA_DIR / filename
    if not file_path.exists():
        print(f"SKIPPED: File not found: {file_path}")
        return []

    df = pd.read_csv(file_path, low_memory=False)
    if target not in df.columns:
        print(f"SKIPPED: Target '{target}' was not found.")
        return []

    df = df.dropna(subset=[target]).copy()
    df[target] = df[target].astype(str).str.strip()
    df = df[df[target].ne("") & df[target].ne("nan")].copy()

    columns_to_drop = [target] + (drop_columns or [])
    X = df.drop(columns=[c for c in columns_to_drop if c in df.columns]).copy()
    y_original = df[target].copy()

    # Remove constant features.
    X = X.loc[:, X.nunique(dropna=False) > 1]
    if X.empty:
        print("SKIPPED: No usable features remain.")
        return []

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_original.astype(str))

    class_counts = pd.Series(y).value_counts()
    if len(encoder.classes_) < 2 or len(y) < 10 or class_counts.min() < 2:
        print("SKIPPED: Insufficient target classes/records.")
        return []

    print("Records:", len(X))
    print("Original feature count:", len(X.columns))
    print("Target classes:", encoder.classes_.tolist())
    print("Class counts:", y_original.value_counts().to_dict())

    # Basic duplicate-target conflict check.
    check = X.copy()
    check["_target_for_check"] = y
    conflicting = int((check.groupby(list(X.columns), dropna=False)["_target_for_check"].nunique() > 1).sum())
    print("Identical feature groups with conflicting targets:", conflicting)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    models = {
        "LogisticRegression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "SVM": SVC(probability=True, class_weight="balanced", random_state=42, cache_size=1000),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100, max_depth=3, learning_rate=0.05,
            eval_metric="mlogloss", random_state=42, n_jobs=2, verbosity=0
        ),
    }

    cv_splits = min(5, int(pd.Series(y_train).value_counts().min()))
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42) if cv_splits >= 2 else None
    results = []
    best_f1, best_name, best_pipeline = -1, None, None

    for model_name, model in models.items():
        try:
            pipeline = build_pipeline(X_train, model, USE_FEATURE_SELECTION)
            pipeline.fit(X_train, y_train)
            predictions = pipeline.predict(X_test)
            probabilities = pipeline.predict_proba(X_test)

            accuracy = accuracy_score(y_test, predictions)
            precision = precision_score(y_test, predictions, average="weighted", zero_division=0)
            recall = recall_score(y_test, predictions, average="weighted", zero_division=0)
            f1 = f1_score(y_test, predictions, average="weighted", zero_division=0)

            try:
                if len(encoder.classes_) == 2:
                    auc = roc_auc_score(y_test, probabilities[:, 1])
                else:
                    auc = roc_auc_score(
                        y_test, probabilities, multi_class="ovr", average="weighted",
                        labels=list(range(len(encoder.classes_)))
                    )
            except ValueError:
                auc = float("nan")

            cv_mean, cv_std = float("nan"), float("nan")
            if cv is not None:
                scores = cross_val_score(
                    build_pipeline(X_train, model, USE_FEATURE_SELECTION),
                    X_train, y_train, cv=cv, scoring="accuracy", n_jobs=1
                )
                cv_mean, cv_std = scores.mean(), scores.std()

            print(f"\nModel: {model_name}")
            print(f"Feature selection enabled: {USE_FEATURE_SELECTION}")
            print(f"Test accuracy: {accuracy:.3f}")
            print(f"CV accuracy: {cv_mean:.3f} +/- {cv_std:.3f}")
            print(f"Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f} | ROC-AUC: {auc:.3f}")
            print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
            print(classification_report(
                y_test, predictions,
                labels=list(range(len(encoder.classes_))),
                target_names=[str(c) for c in encoder.classes_],
                zero_division=0
            ))

            model_path = MODEL_DIR / f"{name}_{model_name}.joblib"
            joblib.dump({
                "pipeline": pipeline,
                "target": target,
                "classes": encoder.classes_.tolist(),
                "features": X.columns.tolist(),
                "dataset": name,
                "feature_selection": USE_FEATURE_SELECTION,
                "max_selected_features": MAX_SELECTED_FEATURES,
                "test_accuracy": float(accuracy),
                "cv_accuracy_mean": float(cv_mean),
                "cv_accuracy_std": float(cv_std),
                "test_f1_weighted": float(f1),
            }, model_path)
            print("Saved:", model_path.name)

            results.append({
                "Dataset": name, "Model": model_name,
                "Feature_Selection": USE_FEATURE_SELECTION,
                "Original_Features": len(X.columns),
                "Accuracy": accuracy, "CV_Accuracy_Mean": cv_mean,
                "CV_Accuracy_Std": cv_std, "Precision": precision,
                "Recall": recall, "F1_score": f1, "ROC_AUC": auc,
                "Test_records": len(X_test),
                "Conflicting_duplicate_groups": conflicting,
            })

            if f1 > best_f1:
                best_f1, best_name, best_pipeline = f1, model_name, pipeline

        except Exception as error:
            print(f"ERROR in {model_name}: {error}")

    if best_pipeline is not None:
        best_path = MODEL_DIR / f"{name}_BestModel.joblib"
        joblib.dump({
            "pipeline": best_pipeline,
            "target": target,
            "classes": encoder.classes_.tolist(),
            "features": X.columns.tolist(),
            "dataset": name,
            "feature_selection": USE_FEATURE_SELECTION,
        }, best_path)
        print(f"\nBest model by weighted F1: {best_name} (F1={best_f1:.3f})")
        print("Saved best model:", best_path.name)

    return results


def main():
    datasets = [
        ("Kidney", "kidney_clean.csv", "affected", ["grf", "htn", "dm", "cad"]),
        ("Liver", "liver_clean.csv", "Dataset", []),
        ("Metabolic", "dataR2_clean.csv", "Classification", []),
        ("HeartFailure", "heart_clean.csv", "DEATH_EVENT", []),
    ]

    all_results = []
    for name, filename, target, drop_columns in datasets:
        all_results.extend(train_dataset(name, filename, target, drop_columns))

    if all_results:
        results_df = pd.DataFrame(all_results)
        output_path = PROJECT_DIR / "model_results_feature_selection.csv"
        results_df.to_csv(output_path, index=False)
        print("\n" + "=" * 65)
        print("FEATURE-SELECTION TRAINING COMPLETED")
        print("=" * 65)
        print(results_df.to_string(index=False))
        print(f"\nResults saved to: {output_path}")
        print(f"Models saved in: {MODEL_DIR}")
    else:
        print("No models were trained. Check file paths and datasets.")


if __name__ == "__main__":
    main()
