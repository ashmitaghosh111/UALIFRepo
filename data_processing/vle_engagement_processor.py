import pandas as pd
from pathlib import Path

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DATA_PATH = PROJECT_ROOT / "dataset" / "raw" / "oulad"

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

STUDENT_VLE_PATH = RAW_DATA_PATH / "studentVle.csv"

VLE_PATH = PROCESSED_PATH / "vle.csv"

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

CHUNK_SIZE = 100000


# ---------------------------------------------------------
# 1. LOAD VLE RESOURCE METADATA
# ---------------------------------------------------------

def load_vle_metadata():

    print("\n1. LOADING VLE RESOURCE METADATA")

    vle = pd.read_csv(VLE_PATH)

    required_columns = [
        "id_site",
        "activity_type"
    ]

    missing_columns = [
        column for column in required_columns
        if column not in vle.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns in vle.csv: {missing_columns}"
        )

    if vle["id_site"].duplicated().any():
        raise ValueError(
            "Duplicate id_site values found in VLE metadata."
        )

    print("VLE resources loaded:", len(vle))

    print("\nActivity types:")
    print(vle["activity_type"].value_counts())

    return vle[required_columns]


# ---------------------------------------------------------
# 2. PROCESS STUDENT VLE DATA IN CHUNKS
# ---------------------------------------------------------

def process_vle_engagement(vle_metadata):

    print("\n2. PROCESSING STUDENT VLE DATA")

    if not STUDENT_VLE_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {STUDENT_VLE_PATH}"
        )

    # Store aggregated results from each chunk.

    learner_results = []
    activity_results = []

    chunk_number = 0
    total_records = 0
    unmatched_resource_records = 0
    invalid_records = 0

    for chunk in pd.read_csv(
        STUDENT_VLE_PATH,
        chunksize=CHUNK_SIZE
    ):

        chunk_number += 1

        total_records += len(chunk)

        # Check required columns.

        required_columns = [
            "id_student",
            "code_module",
            "code_presentation",
            "id_site",
            "date",
            "sum_click"
        ]

        missing_columns = [
            column for column in required_columns
            if column not in chunk.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns in studentVle.csv: {missing_columns}"
            )

        # Convert numerical columns safely.

        chunk["sum_click"] = pd.to_numeric(
            chunk["sum_click"],
            errors="coerce"
        )

        chunk["date"] = pd.to_numeric(
            chunk["date"],
            errors="coerce"
        )

        # Identify invalid interaction records.

        invalid_mask = (
            chunk["id_student"].isna()
            | chunk["id_site"].isna()
            | chunk["sum_click"].isna()
            | (chunk["sum_click"] < 0)
        )

        invalid_records += int(invalid_mask.sum())

        # Exclude invalid records from aggregation,
        # without modifying the original dataset.

        valid_chunk = chunk.loc[~invalid_mask].copy()

        # Attach resource activity metadata.

        enriched_chunk = valid_chunk.merge(
            vle_metadata,
            on="id_site",
            how="left",
            validate="many_to_one",
            indicator=True
        )

        unmatched_resource_records += int(
            (enriched_chunk["_merge"] == "left_only").sum()
        )

        enriched_chunk = enriched_chunk.drop(
            columns=["_merge"]
        )

        enriched_chunk["activity_type"] = (
            enriched_chunk["activity_type"]
            .fillna("UNKNOWN")
        )

        # Aggregate by learner and learning context.

        learner_aggregation = enriched_chunk.groupby(
            [
                "id_student",
                "code_module",
                "code_presentation"
            ],
            as_index=False
        ).agg(
            total_clicks=("sum_click", "sum"),
            interaction_records=("id_site", "size"),
            zero_click_records=(
                "sum_click",
                lambda values: (values == 0).sum()
            )
        )

        learner_results.append(learner_aggregation)

        # Aggregate by learner context and activity type.

        activity_aggregation = enriched_chunk.groupby(
            [
                "id_student",
                "code_module",
                "code_presentation",
                "activity_type"
            ],
            as_index=False
        ).agg(
            activity_clicks=("sum_click", "sum"),
            activity_interactions=("id_site", "size")
        )

        activity_results.append(activity_aggregation)

        print(
            f"Processed chunk {chunk_number}: "
            f"{len(chunk)} records"
        )

    if not learner_results:
        raise ValueError("No valid VLE interaction records found.")

    # Combine chunk-level aggregations.

    learner_data = pd.concat(
        learner_results,
        ignore_index=True
    )

    learner_data = learner_data.groupby(
        [
            "id_student",
            "code_module",
            "code_presentation"
        ],
        as_index=False
    ).agg(
        total_clicks=("total_clicks", "sum"),
        interaction_records=("interaction_records", "sum"),
        zero_click_records=("zero_click_records", "sum")
    )

    activity_data = pd.concat(
        activity_results,
        ignore_index=True
    )

    activity_data = activity_data.groupby(
        [
            "id_student",
            "code_module",
            "code_presentation",
            "activity_type"
        ],
        as_index=False
    ).agg(
        activity_clicks=("activity_clicks", "sum"),
        activity_interactions=("activity_interactions", "sum")
    )

    print("\nTotal source interaction records:", total_records)
    print("Invalid records excluded:", invalid_records)
    print("Unmatched resource records:", unmatched_resource_records)

    print("Unique learner contexts with VLE activity:",
          len(learner_data))

    return learner_data, activity_data


# ---------------------------------------------------------
# 3. CONNECT VLE DATA WITH UALIF LEARNER IDENTITY
# ---------------------------------------------------------

def integrate_ualif_learner_identity(learner_data):

    print("\n3. INTEGRATING UALIF LEARNER IDENTITIES")

    identity_path = (
        PROCESSED_PATH / "unified_learner_identity.csv"
    )

    learner_identity = pd.read_csv(identity_path)

    integrated_data = learner_data.merge(
        learner_identity[
            [
                "unified_learner_id",
                "id_student",
                "code_module",
                "code_presentation"
            ]
        ],
        on=[
            "id_student",
            "code_module",
            "code_presentation"
        ],
        how="left",
        validate="one_to_one",
        indicator=True
    )

    unmatched_learners = int(
        (integrated_data["_merge"] == "left_only").sum()
    )

    integrated_data = integrated_data.drop(
        columns=["_merge"]
    )

    print("VLE learner contexts:", len(integrated_data))
    print("Unmatched learner contexts:", unmatched_learners)

    return integrated_data


# ---------------------------------------------------------
# 4. SAVE ENGAGEMENT OUTPUTS
# ---------------------------------------------------------

def save_engagement_outputs(learner_data, activity_data):

    print("\n4. SAVING ENGAGEMENT OUTPUTS")

    learner_data.to_csv(
        PROCESSED_PATH / "harmonized_vle_engagement.csv",
        index=False
    )

    activity_data.to_csv(
        PROCESSED_PATH / "vle_activity_type_summary.csv",
        index=False
    )

    print("Saved: harmonized_vle_engagement.csv")
    print("Saved: vle_activity_type_summary.csv")


# ---------------------------------------------------------
# MAIN EXECUTION
# ---------------------------------------------------------

def main():

    vle_metadata = load_vle_metadata()

    learner_data, activity_data = process_vle_engagement(
        vle_metadata
    )

    integrated_data = integrate_ualif_learner_identity(
        learner_data
    )

    save_engagement_outputs(
        integrated_data,
        activity_data
    )

    print("\n" + "=" * 65)
    print("UALIF VLE ENGAGEMENT PROCESSING COMPLETED")
    print("=" * 65)

    print("Learner contexts with engagement data:",
          len(integrated_data))

    print("Total clicks:",
          integrated_data["total_clicks"].sum())

    print("Total interaction records:",
          integrated_data["interaction_records"].sum())

    print("\nOutput directory:")
    print(PROCESSED_PATH)


if __name__ == "__main__":
    main()
