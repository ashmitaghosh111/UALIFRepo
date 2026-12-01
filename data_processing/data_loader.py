import pandas as pd
from pathlib import Path


# ==========================================
# UALIF - DATA LOADER
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "raw" / "oulad"


def load_dataset(filename):

    """
    Loads an individual OULAD CSV dataset.
    """

    file_path = RAW_DATA_PATH / filename

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    print(f"Loading dataset: {filename}")

    df = pd.read_csv(file_path)

    print(f"Records loaded: {len(df)}")

    return df


def load_core_datasets():

    """
    Loads the core OULAD datasets required
    for initial UALIF development.
    """

    datasets = {

        "student_info": load_dataset("studentInfo.csv"),

        "student_assessment": load_dataset(
            "studentAssessment.csv"
        ),

        "assessments": load_dataset("assessments.csv"),

        "vle": load_dataset("vle.csv"),

        "student_registration": load_dataset(
            "studentRegistration.csv"
        ),

        "courses": load_dataset("courses.csv")

    }

    return datasets


def load_student_vle_chunks(chunk_size=100000):

    """
    Reads large VLE activity data in chunks
    to reduce memory consumption.
    """

    file_path = RAW_DATA_PATH / "studentVle.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    return pd.read_csv(
        file_path,
        chunksize=chunk_size
    )


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":

    print("=" * 60)

    print("UALIF - DATA INGESTION MODULE")

    print("=" * 60)

    datasets = load_core_datasets()

    print("\nDATASET SUMMARY")

    for name, df in datasets.items():

        print(
            f"{name}: {df.shape[0]} rows, "
            f"{df.shape[1]} columns"
        )

    print("\nDATA LOADING COMPLETED")