
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent.parent
path = PROJECT_DIR / "data" / "cleaned" / "kidney_clean.csv"

df = pd.read_csv(path)

target = "affected"

# Check exact duplicate rows
print("Exact duplicate rows:", df.duplicated().sum())

# Check duplicate feature rows, ignoring the target
X = df.drop(columns=[target])
print(
    "Duplicate feature rows:",
    X.duplicated().sum()
)

# Check whether identical feature rows have conflicting labels
check = df.groupby(
    X.columns.tolist(),
    dropna=False
)[target].nunique()

print(
    "Feature groups with conflicting labels:",
    (check > 1).sum()
)

# Inspect how the remaining features relate to the target
for col in ["bp limit", "al", "rbc", "pc", "hemo"]:
    if col in df.columns:
        print(f"\n--- {col} ---")
        print(pd.crosstab(df[col], df[target]))

print("\nCheck complete.")
