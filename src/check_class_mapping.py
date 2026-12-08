
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
path = PROJECT_DIR / "data" / "ckd-dataset-v2.csv"

df = pd.read_csv(path)

# Remove metadata rows
df = df.iloc[2:].reset_index(drop=True)

print("Original class vs affected:")
print(pd.crosstab(df["class"], df["affected"], dropna=False))

print("\nStage vs affected:")
print(pd.crosstab(df["stage"], df["affected"], dropna=False))

print("\nGRF vs affected:")
print(pd.crosstab(df["grf"], df["affected"], dropna=False))

print("\nMissing target values:")
print(df["affected"].isna().sum())
