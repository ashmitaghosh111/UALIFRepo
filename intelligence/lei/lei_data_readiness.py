import pandas as pd
from pathlib import Path

# --------------------------------------------------
# PATH CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

FILES = {
    "ULP": PROCESSED_PATH / "unified_learner_profile.csv",
    "VLE Engagement": PROCESSED_PATH / "harmonized_vle_engagement.csv",
    "Activity Type Summary": PROCESSED_PATH / "vle_activity_type_summary.csv"
}


# --------------------------------------------------
# FUNCTION: LOAD AND INSPECT DATASET
# --------------------------------------------------

def inspect_dataset(name, file_path):

    print("\n" + "=" * 70)
    print(f"DATASET: {name}")
    print("=" * 70)

    if not file_path.exists():
        print(f"File not found: {file_path}")
        return

    df = pd.read_csv(file_path)

    print("\n1. Dataset dimensions")
    print("Rows:", df.shape[0])
    print("Columns:", df.shape[1])

    print("\n2. Column names")
    for column in df.columns:
        print("-", column)

    print("\n3. Data types")
    print(df.dtypes)

    print("\n4. First five records")
    print(df.head().to_string())

    print("\n5. Missing value analysis")
    missing = pd.DataFrame({
        "Missing_Count": df.isnull().sum(),
        "Missing_Percentage": (
            df.isnull().sum() / len(df) * 100
        ).round(2)
    })

    print(missing[missing["Missing_Count"] > 0])

    print("\n6. Numerical feature statistics")
    numeric_columns = df.select_dtypes(include="number").columns

    if len(numeric_columns) > 0:
        print(df[numeric_columns].describe().round(2).to_string())
    else:
        print("No numerical columns available.")

    return df


# --------------------------------------------------
# MAIN EXECUTION
# --------------------------------------------------

if __name__ == "__main__":

    datasets = {}

    for name, path in FILES.items():
        df = inspect_dataset(name, path)

        if df is not None:
            datasets[name] = df

    print("\n" + "=" * 70)
    print("LEI DATA READINESS CHECK COMPLETED")
    print("=" * 70)
