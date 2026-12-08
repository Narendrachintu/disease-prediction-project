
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
    recall_score
)

from xgboost import XGBClassifier


print("Loading Diabetes Dataset...")

# 1. Load dataset
df = pd.read_csv(
    "data/cleaned/diabetes_readmission_clean.csv",
    low_memory=False
)

target = "readmitted"
group_column = "patient_nbr"

df = df.dropna(subset=[target, group_column]).copy()

# Keep patient IDs for grouping, but do not use them as features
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

# 2. Convert target labels to numbers
class_names = ["<30", ">30", "NO"]

class_to_number = {
    label: index
    for index, label in enumerate(class_names)
}

y_encoded = y.map(class_to_number)

if y_encoded.isna().any():
    raise ValueError("Unexpected target label found in readmitted column.")

y_encoded = y_encoded.astype(int)

# 3. Patient-level split
splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y_encoded, groups=groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y_encoded.iloc[train_idx]
y_test = y_encoded.iloc[test_idx]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Training patients:", groups.iloc[train_idx].nunique())
print("Testing patients:", groups.iloc[test_idx].nunique())

# 4. Identify column types
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

# 5. Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 6. Calculate class weights from training data
class_counts = y_train.value_counts().to_dict()
total = len(y_train)
number_of_classes = len(class_names)

class_weights = {
    label: total / (number_of_classes * class_counts.get(label, 1))
    for label in range(number_of_classes)
}

sample_weights = y_train.map(class_weights).to_numpy()

# 7. Create XGBoost pipeline
xgb_model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    ))
])

# 8. Train
print("\nTraining XGBoost...")

xgb_model.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights
)

# 9. Predict
predictions = xgb_model.predict(X_test)

# 10. Evaluate
accuracy = accuracy_score(y_test, predictions)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

minority_recall = recall_score(
    y_test,
    predictions,
    labels=[0],
    average=None,
    zero_division=0
)[0]

print("\nXGBOOST RESULTS")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("<30 Recall:", round(minority_recall, 4))

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=[0, 1, 2],
    target_names=class_names,
    zero_division=0
))

# 11. Save model separately
joblib.dump(
    {
        "pipeline": xgb_model,
        "features": X.columns.tolist(),
        "task_type": "classification",
        "target": target,
        "class_names": class_names
    },
    "models/Diabetes_XGBoost_Model.joblib"
)

print("\nXGBoost model saved successfully!")
