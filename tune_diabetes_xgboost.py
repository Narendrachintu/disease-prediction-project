
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    recall_score,
    make_scorer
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

# 2. Encode target
class_names = ["<30", ">30", "NO"]

class_to_number = {
    name: index for index, name in enumerate(class_names)
}

y = y.map(class_to_number).astype(int)

# 3. Patient-level train/test split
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

groups_train = groups.iloc[train_idx]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 4. Preprocessing
numeric_features = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["number"]
).columns.tolist()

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

# 5. Calculate class weights
class_counts = y_train.value_counts().to_dict()
total = len(y_train)

class_weights = {
    label: total / (3 * class_counts[label])
    for label in range(3)
}

sample_weights = y_train.map(class_weights).to_numpy()

# 6. Create pipeline
pipeline = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", XGBClassifier(
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=1
    ))
])

# 7. Hyperparameter search space
param_grid = {
    "classifier__n_estimators": [200, 300, 400],
    "classifier__max_depth": [3, 4, 5, 6],
    "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
    "classifier__subsample": [0.7, 0.8, 0.9],
    "classifier__colsample_bytree": [0.7, 0.8, 0.9],
    "classifier__min_child_weight": [1, 3, 5],
    "classifier__reg_lambda": [1, 3, 5]
}

# 8. Tune using macro F1
search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=12,
    scoring="f1_macro",
    cv=3,
    random_state=42,
    verbose=2,
    n_jobs=1
)

print("\nStarting Hyperparameter Tuning...")

search.fit(
    X_train,
    y_train,
    classifier__sample_weight=sample_weights
)

print("\nBest Parameters:")
print(search.best_params_)

print("\nBest Cross-Validation Macro F1:")
print(round(search.best_score_, 4))

# 9. Evaluate on untouched test set
best_model = search.best_estimator_

predictions = best_model.predict(X_test)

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

print("\nTUNED XGBOOST RESULTS")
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

# 10. Save tuned model
joblib.dump(
    {
        "pipeline": best_model,
        "features": X.columns.tolist(),
        "task_type": "classification",
        "target": target,
        "class_names": class_names
    },
    "models/Diabetes_Tuned_XGBoost_Model.joblib"
)

print("\nTuned XGBoost model saved successfully!")
