import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpi_assessment_normalized_scores.csv"
ASSESSMENTS_FILE = PROCESSED_PATH / "assessments.csv"

OUTPUT_FILE = PROCESSED_PATH / "lpri_progression_analysis.csv"


def load_data():

    df = pd.read_csv(INPUT_FILE)
    assessments = pd.read_csv(ASSESSMENTS_FILE)

    # Retrieve actual assessment dates using assessment IDs.
    df = df.merge(
        assessments[["id_assessment", "date"]],
        on="id_assessment",
        how="left",
        validate="many_to_one"
    )

    df["date"] = pd.to_numeric(df["date"], errors="coerce")
    df["assessment_percentile"] = pd.to_numeric(
        df["assessment_percentile"], errors="coerce"
    )

    # Preserve records with missing assessment dates for reporting,
    # but exclude them from chronological progression calculations.
    missing_dates = df["date"].isna().sum()

    print("Total assessment records:", len(df))
    print("Records with missing assessment dates:", missing_dates)

    df = df.dropna(
        subset=["unified_learner_id", "assessment_percentile", "date"]
    ).copy()

    print("Valid records for chronological analysis:", len(df))

    return df


def calculate_progression(df):

    print("\nCalculating chronological learner progression...")

    df = df.sort_values(
        ["unified_learner_id", "date", "id_assessment"]
    ).copy()

    df["previous_percentile"] = (
        df.groupby("unified_learner_id")["assessment_percentile"].shift(1)
    )

    df["percentile_change"] = (
        df["assessment_percentile"] - df["previous_percentile"]
    )

    df["progression_status"] = "BASELINE"

    df.loc[df["percentile_change"] > 0, "progression_status"] = "IMPROVED"
    df.loc[df["percentile_change"] < 0, "progression_status"] = "DECLINED"
    df.loc[df["percentile_change"] == 0, "progression_status"] = "UNCHANGED"

    return df


def generate_learner_summary(df):

    print("\nGenerating learner-level progression summary...")

    summary = (
        df.groupby("unified_learner_id")
        .agg(
            assessment_count=("assessment_percentile", "count"),
            initial_percentile=("assessment_percentile", "first"),
            final_percentile=("assessment_percentile", "last"),
            average_percentile=("assessment_percentile", "mean"),
            assessment_dates=("date", "nunique")
        )
        .reset_index()
    )

    summary["overall_progression_change"] = (
        summary["final_percentile"] - summary["initial_percentile"]
    )

    eligible = summary["assessment_count"] >= 2

    summary["progression_evidence_status"] = "INSUFFICIENT_EVIDENCE"

    summary.loc[
        eligible, "progression_evidence_status"
    ] = "SUFFICIENT_FOR_TREND_ANALYSIS"

    summary["overall_progression_status"] = "INSUFFICIENT_EVIDENCE"

    summary.loc[
        eligible & (summary["overall_progression_change"] > 0),
        "overall_progression_status"
    ] = "IMPROVING"

    summary.loc[
        eligible & (summary["overall_progression_change"] < 0),
        "overall_progression_status"
    ] = "DECLINING"

    summary.loc[
        eligible & (summary["overall_progression_change"] == 0),
        "overall_progression_status"
    ] = "STABLE"

    return summary


def analyse_results(df, summary):

    print("\n========== LPrI PROGRESSION ANALYSIS ==========")

    print("\nConsecutive assessment changes:")
    print(df["progression_status"].value_counts())

    print("\nOverall learner progression:")
    print(summary["overall_progression_status"].value_counts())

    print("\nOverall progression change statistics:")
    print(
        summary.loc[
            summary["assessment_count"] >= 2,
            "overall_progression_change"
        ].describe().round(2)
    )

    print("\nEvidence availability:")
    print(summary["progression_evidence_status"].value_counts())


def save_results(df, summary):

    df.to_csv(
        PROCESSED_PATH / "lpri_assessment_progression.csv",
        index=False
    )

    summary.to_csv(OUTPUT_FILE, index=False)

    print("\nAssessment-level results saved:")
    print(PROCESSED_PATH / "lpri_assessment_progression.csv")

    print("\nLearner-level results saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    data = load_data()

    progression_data = calculate_progression(data)

    learner_summary = generate_learner_summary(progression_data)

    analyse_results(progression_data, learner_summary)

    save_results(progression_data, learner_summary)

    print("\nLPrI progression analysis completed successfully.")