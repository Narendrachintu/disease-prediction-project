
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
CLEAN_DIR = DATA_DIR / "cleaned"

LIVER_COLUMNS = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphotase", "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase", "Total_Proteins",
    "Albumin", "Albumin_Globulin_Ratio", "Dataset"
]


def clean_datasets():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Kidney dataset
    path = DATA_DIR / "ckd-dataset-v2.csv"

    if path.exists():
        print("\n" + "=" * 50)
        print("KIDNEY DATASET: ORIGINAL DATA INSPECTION")
        print("=" * 50)

        # Read the original file without modifying it
        original_df = pd.read_csv(path)

        print("\nOriginal dataset shape:")
        print(original_df.shape)

        print("\nOriginal column names:")
        print(original_df.columns.tolist())

        print("\nFirst 5 original rows:")
        print(original_df.head().to_string())

        if "affected" in original_df.columns:
            print("\nOriginal affected target distribution:")
            print(
                original_df["affected"]
                .value_counts(dropna=False)
                .to_string()
            )
        else:
            print("\nWARNING: 'affected' column not found.")

        # Apply the existing cleaning steps
        df = original_df.iloc[2:].reset_index(drop=True)

        df = df.drop(
            columns=["class", "stage"],
            errors="ignore"
        )

        df = df.dropna(subset=["affected"])

        # Save the cleaned dataset
        output_path = CLEAN_DIR / "kidney_clean.csv"
        df.to_csv(output_path, index=False)

        print("\nCleaned kidney dataset shape:")
        print(df.shape)

        print("\nCleaned target distribution:")
        print(df["affected"].value_counts(dropna=False).to_string())

        print(f"\nSaved to: {output_path}")

    else:
        print(f"Kidney dataset not found: {path}")

    # 2. Liver dataset
    path = DATA_DIR / "Indian Liver Patient Dataset (ILPD).csv"

    if path.exists():
        df = pd.read_csv(path, header=None)

        if df.shape[1] == len(LIVER_COLUMNS):
            df.columns = LIVER_COLUMNS
            df = df.drop_duplicates()

            output_path = CLEAN_DIR / "liver_clean.csv"
            df.to_csv(output_path, index=False)

            print("\nCleaned liver dataset:", df.shape)
        else:
            print(
                "Unexpected liver dataset column count:",
                df.shape[1]
            )

    # 3. Breast-cancer-risk classification dataset
    path = DATA_DIR / "dataR2.csv"

    if path.exists():
        df = pd.read_csv(path)
        df = df.drop_duplicates()

        output_path = CLEAN_DIR / "dataR2_clean.csv"
        df.to_csv(output_path, index=False)

        print("\nCleaned dataR2 dataset:", df.shape)

    # 4. Heart failure clinical records
    path = DATA_DIR / "heart_failure_clinical_records_dataset.csv"

    if path.exists():
        df = pd.read_csv(path)
        df = df.drop_duplicates()

        output_path = CLEAN_DIR / "heart_clean.csv"
        df.to_csv(output_path, index=False)

        print("\nCleaned heart dataset:", df.shape)

    # 5. Diabetes hospital readmission dataset
    path = DATA_DIR / "diabetic_data.csv"

    if path.exists():
        df = pd.read_csv(path, na_values=["?"])
        df = df.drop_duplicates()

        output_path = CLEAN_DIR / "diabetes_readmission_clean.csv"
        df.to_csv(output_path, index=False)

        print("\nCleaned readmission dataset:", df.shape)

    # 6. Parkinson's UPDRS severity dataset
    path = DATA_DIR / "parkinsons_updrs.data"

    if path.exists():
        df = pd.read_csv(path)
        df = df.drop_duplicates()

        output_path = CLEAN_DIR / "parkinsons_clean.csv"
        df.to_csv(output_path, index=False)

        print("\nPrepared Parkinson's severity dataset:", df.shape)

    print("\nCleaning complete. Original files were not changed.")


if __name__ == "__main__":
    clean_datasets()
