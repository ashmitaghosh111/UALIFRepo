import pandas as pd
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

# Source files required for XAI
source_files = [
    "unified_learner_intelligence.csv",
    "lpi_method_comparison.csv",
    "lpri_candidate_model_scores.csv",
    "lei_interpreted_profiles.csv",
    "lci_interpreted_profiles.csv",
    "lei_activity_diversity_features.csv",
    "lci_corrected_normalized_features.csv",
    "lpri_date_level_features.csv"
]

print("\n====================================")
print("UALIF XAI SOURCE INSPECTION")
print("====================================")

for filename in source_files:

    file_path = PROCESSED_PATH / filename

    print("\n------------------------------------")
    print("FILE:", filename)
    print("------------------------------------")

    if not file_path.exists():
        print("STATUS: FILE NOT FOUND")
        continue

    df = pd.read_csv(file_path, nrows=5)

    print("Columns:")
    print(df.columns.tolist())

    print("\nSample records:")
    print(df.head(2).to_string(index=False))

print("\n====================================")
print("SOURCE INSPECTION COMPLETED")
print("====================================")
