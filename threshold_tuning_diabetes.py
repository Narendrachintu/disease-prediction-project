
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    precision_score,
    recall_score
)

from xgboost import XGBClassifier


# 1. Load dataset
print("Loading Diabetes Dataset...")

df = pd.read_csv(
    "data/cleaned/diabetes_readmission_clean.csv",
    low_memory=False
)

target = "readmitted"
group_column = "patient_nbr"

df = df.dropna(subset=[target, group_column]).copy()

groups = df[group_column]

X = df.drop(
    columns=[target, "encounter_id", "patient_nbr"],
    errors="ignore"
)

y = df[target].astype(str)

X = X.replace(
    ["?", " ?", "Unknown/Invalid"],
    np.nan
)

X = X.dropna(axis=1, how="all")

class_names = ["<30", ">30", "NO"]

class_to_number = {
    name: index for index, name in enumerate(class_names)
}

y = y.map(class_to_number).astype(int)


# 2. Create patient-level test split
test_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_val_idx, test_idx = next(
    test_split.split(X, y, groups=groups)
)

X_train_val = X.iloc[train_val_idx]
y_train_val = y.iloc[train_val_idx]
groups_train_val = groups.iloc[train_val_idx]

X_test = X.iloc[test_idx]
y_test = y.iloc[test_idx]

print("Test records:", len(X_test))


# 3. Create patient-level validation split
validation_split = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=123
)

train_idx, val_idx = next(
    validation_split.split(
        X_train_val,
        y_train_val,
        groups=groups_train_val
    )
)

X_train = X_train_val.iloc[train_idx]
y_train = y_train_val.iloc[train_idx]

X_val = X_train_val.iloc[val_idx]
y_val = y_train_val.iloc[val_idx]

print("Training records:", len(X_train))
print("Validation records:", len(X_val))


# 4. Preprocessing
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])


# 5. Calculate class weights using training data only
class_counts = y_train.value_counts().to_dict()
total = len(y_train)

class_weights = {
    label: total / (3 * class_counts[label])
    for label in range(3)
}

sample_weights = y_train.map(class_weights).to_numpy()


# 6. Train tuned XGBoost
print("\nTraining XGBoost...")

model = Pipeline([
    ("preprocessor", preprocessor),

    ("classifier", XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=400,
        max_depth=6,
        learning_rate=0.1,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.7,
        reg_lambda=5,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    ))
])

model.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights
)


# 7. Get validation probabilities
print("\nCalculating validation probabilities...")

val_probabilities = model.predict_proba(X_val)

# Class 0 represents <30
minority_probabilities = val_probabilities[:, 0]

# 8. Find the best threshold using validation data
threshold_results = []

for threshold in np.arange(0.10, 0.81, 0.05):

    predictions = np.argmax(val_probabilities, axis=1)

    # Predict <30 when its probability crosses threshold
    minority_mask = minority_probabilities >= threshold

    predictions[minority_mask] = 0

    precision = precision_score(
        y_val,
        predictions,
        labels=[0],
        average=None,
        zero_division=0
    )[0]

    recall = recall_score(
        y_val,
        predictions,
        labels=[0],
        average=None,
        zero_division=0
    )[0]

    macro_f1 = f1_score(
        y_val,
        predictions,
        average="macro"
    )

    threshold_results.append({
        "Threshold": round(float(threshold), 2),
        "Precision": precision,
        "Recall": recall,
        "Macro_F1": macro_f1
    })

results = pd.DataFrame(threshold_results)

print("\nVALIDATION THRESHOLD RESULTS")
print(results.round(4).to_string(index=False))

# Select threshold with best validation macro F1
best_row = results.loc[results["Macro_F1"].idxmax()]
best_threshold = float(best_row["Threshold"])

print("\nSelected threshold:", best_threshold)


# 9. Evaluate on untouched test data
test_probabilities = model.predict_proba(X_test)

test_predictions = np.argmax(test_probabilities, axis=1)

test_minority_mask = test_probabilities[:, 0] >= best_threshold

test_predictions[test_minority_mask] = 0

print("\nFINAL TEST RESULTS")

print(
    "Accuracy:",
    round(accuracy_score(y_test, test_predictions), 4)
)

print(
    "Macro F1:",
    round(f1_score(y_test, test_predictions, average="macro"), 4)
)

print(
    "<30 Precision:",
    round(precision_score(
        y_test, test_predictions,
        labels=[0], average=None, zero_division=0
    )[0], 4)
)

print(
    "<30 Recall:",
    round(recall_score(
        y_test, test_predictions,
        labels=[0], average=None, zero_division=0
    )[0], 4)
)

print("\nClassification Report:")

print(classification_report(
    y_test,
    test_predictions,
    labels=[0, 1, 2],
    target_names=class_names,
    zero_division=0
))


# 10. Save model and threshold
joblib.dump(
    {
        "pipeline": model,
        "features": X.columns.tolist(),
        "task_type": "classification",
        "target": target,
        "class_names": class_names,
        "minority_threshold": best_threshold
    },
    "models/Diabetes_Threshold_Tuned_Model.joblib"
)

results.to_csv(
    "diabetes_threshold_results.csv",
    index=False
)

print("\nThreshold-tuned model saved successfully!")
