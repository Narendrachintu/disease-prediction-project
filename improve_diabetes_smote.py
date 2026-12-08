
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    recall_score
)

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline


# 1. Load dataset
print("Loading Diabetes Dataset...")

df = pd.read_csv(
    "data/cleaned/diabetes_readmission_clean.csv",
    low_memory=False
)

target = "readmitted"

df = df.dropna(subset=[target])

X = df.drop(columns=[target, "encounter_id", "patient_nbr"],
            errors="ignore")

y = df[target].astype(str)

X = X.replace(
    ["?", " ?", "Unknown/Invalid"],
    float("nan")
)

X = X.dropna(axis=1, how="all")


# 2. Identify column types
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    exclude=["int64", "float64"]
).columns.tolist()


# 3. Preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# 5. Create SMOTE model pipeline
smote_model = ImbPipeline(steps=[
    ("preprocessor", preprocessor),
    ("smote", SMOTE(random_state=42, k_neighbors=3)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])


# 6. Train model
print("\nTraining Random Forest with SMOTE...")

smote_model.fit(X_train, y_train)


# 7. Evaluate model
predictions = smote_model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

minority_recall = recall_score(
    y_test,
    predictions,
    labels=["<30"],
    average=None,
    zero_division=0
)[0]

print("\nSMOTE MODEL RESULTS")
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("<30 Recall:", round(minority_recall, 4))

print("\nClassification Report:")
print(classification_report(y_test, predictions))


# 8. Save model separately
joblib.dump(
    {
        "pipeline": smote_model,
        "features": X.columns.tolist(),
        "task_type": "classification",
        "target": target
    },
    "models/Diabetes_SMOTE_Model.joblib"
)

print("\nSMOTE model saved successfully!")
