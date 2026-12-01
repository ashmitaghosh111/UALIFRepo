import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

files_to_inspect = [
    "unified_learner_profile.csv",
    "lpi_method_comparison.csv",
    "lpri_candidate_model_scores.csv",
    "lei_interpreted_profiles.csv",
    "lci_interpreted_profiles.csv"
]

for filename in files_to_inspect:

    file_path = PROCESSED_PATH / filename

    print("\n" + "=" * 80)
    print(f"FILE: {filename}")
    print("=" * 80)

    if not file_path.exists():
        print("FILE NOT FOUND")
        continue

    df = pd.read_csv(file_path)

    print("Shape:", df.shape)
    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 2 records:")
    print(df.head(2).to_string(index=False))

    if "unified_learner_id" in df.columns:
        print(
            "\nUnique learner contexts:",
            df["unified_learner_id"].nunique()
        )
        print(
            "Duplicate learner identifiers:",
            df["unified_learner_id"].duplicated().sum()
        )
