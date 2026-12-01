import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

files_to_inspect = [
    "lpi_method_comparison.csv",
    "lpri_candidate_model_scores.csv",
    "lpri_candidate_model_summary.csv",
    "lpri_progression_disagreement.csv",
    "lpri_normalization_summary.csv",
]

for filename in files_to_inspect:
    file_path = PROCESSED_PATH / filename

    print("\n" + "=" * 80)
    print(f"FILE: {filename}")
    print("=" * 80)

    if not file_path.exists():
        print("File not found.")
        continue

    df = pd.read_csv(file_path)

    print(f"\nShape: {df.shape}")
    print("\nColumns:")
    for column in df.columns:
        print(f" - {column}")

    print("\nFirst 3 rows:")
    print(df.head(3).to_string(index=False))