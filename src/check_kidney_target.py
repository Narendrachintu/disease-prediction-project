
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
path = PROJECT_DIR / "data" / "cleaned" / "kidney_clean.csv"

df = pd.read_csv(path)

print("Dataset shape:", df.shape)
print("\nColumn names:")
print(df.columns.tolist())

print("\nTarget distribution:")
print(df["affected"].value_counts(dropna=False))

for col in ["bp limit", "al", "rbc", "pc", "hemo"]:
    if col in df.columns:
        print(f"\n--- {col} ---")
        print(pd.crosstab(df[col], df["affected"], dropna=False))
