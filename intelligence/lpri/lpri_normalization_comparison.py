import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

CANDIDATE_FILE = PROCESSED_PATH / "lpri_candidate_model_scores.csv"
PROFILE_FILE = PROCESSED_PATH / "learner_performance_summary.csv"


def analyze_normalization():

    print("\n========== LPrI NORMALIZATION COMPARISON ==========\n")

    # ------------------------------------------------
    # 1. LOAD DATA
    # ------------------------------------------------

    df = pd.read_csv(CANDIDATE_FILE)
    learner_profile = pd.read_csv(PROFILE_FILE)

    course_context = learner_profile[
        [
            "unified_learner_id",
            "code_module",
            "code_presentation"
        ]
    ].copy()

    if course_context["unified_learner_id"].duplicated().any():
        raise ValueError("Duplicate learner IDs in learner profile.")

    if df["unified_learner_id"].duplicated().any():
        raise ValueError("Duplicate learner IDs in candidate scores.")

    df = df.merge(
        course_context,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    if df[["code_module", "code_presentation"]].isna().any().any():
        raise ValueError("Some learner contexts could not be matched.")

    required = [
        "net_progression_change",
        "improvement_percentage",
        "code_module",
        "code_presentation"
    ]

    if df[required].isna().any().any():
        raise ValueError("Missing values found in required analysis columns.")

    print("Course context successfully restored.")
    print("Candidate records:", len(df))
    print("Unique learner contexts:", df["unified_learner_id"].nunique())

    # ------------------------------------------------
    # 2. CALCULATE NORMALIZATION SCORES
    # ------------------------------------------------

    # Global percentile ranks
    df["global_net_rank"] = (
        df["net_progression_change"].rank(pct=True) * 100
    )

    df["global_improvement_rank"] = (
        df["improvement_percentage"].rank(pct=True) * 100
    )

    df["global_lpri"] = (
        df["global_net_rank"] + df["global_improvement_rank"]
    ) / 2

    # Module-level percentile ranks
    df["module_net_rank"] = df.groupby("code_module")[
        "net_progression_change"
    ].rank(pct=True) * 100

    df["module_improvement_rank"] = df.groupby("code_module")[
        "improvement_percentage"
    ].rank(pct=True) * 100

    df["module_lpri"] = (
        df["module_net_rank"] + df["module_improvement_rank"]
    ) / 2

    # Module-presentation-level percentile ranks
    group_columns = ["code_module", "code_presentation"]

    df["presentation_net_rank"] = df.groupby(group_columns)[
        "net_progression_change"
    ].rank(pct=True) * 100

    df["presentation_improvement_rank"] = df.groupby(group_columns)[
        "improvement_percentage"
    ].rank(pct=True) * 100

    df["presentation_lpri"] = (
        df["presentation_net_rank"]
        + df["presentation_improvement_rank"]
    ) / 2

    # ------------------------------------------------
    # 3. DISTRIBUTION COMPARISON
    # ------------------------------------------------

    models = [
        "global_lpri",
        "module_lpri",
        "presentation_lpri"
    ]

    print("\n========== NORMALIZATION DISTRIBUTIONS ==========\n")

    distribution = df[models].describe().T

    print(distribution.round(3).to_string())

    # ------------------------------------------------
    # 4. RANKING AGREEMENT
    # ------------------------------------------------

    print("\n========== SPEARMAN RANK CORRELATIONS ==========\n")

    correlation = df[models].corr(method="spearman")

    print(correlation.round(4).to_string())

    # ------------------------------------------------
    # 5. TOP QUARTILE AGREEMENT
    # ------------------------------------------------

    print("\n========== TOP QUARTILE AGREEMENT ==========\n")

    for model in models:
        df[f"{model}_top_quartile"] = (
            df[model] >= df[model].quantile(0.75)
        )

    comparisons = [
        ("global_lpri", "module_lpri"),
        ("global_lpri", "presentation_lpri"),
        ("module_lpri", "presentation_lpri")
    ]

    for first, second in comparisons:

        overlap = (
            df[f"{first}_top_quartile"]
            & df[f"{second}_top_quartile"]
        ).sum()

        first_count = df[f"{first}_top_quartile"].sum()
        second_count = df[f"{second}_top_quartile"].sum()

        print(f"\n{first} vs {second}")
        print("Top quartile overlap:", overlap)
        print("First model top quartile:", first_count)
        print("Second model top quartile:", second_count)

        if first_count > 0:
            print(
                "Overlap relative to first model:",
                round(overlap / first_count * 100, 2),
                "%"
            )

        if second_count > 0:
            print(
                "Overlap relative to second model:",
                round(overlap / second_count * 100, 2),
                "%"
            )

    # ------------------------------------------------
    # 6. GROUP SIZE ANALYSIS
    # ------------------------------------------------

    print("\n========== MODULE-PRESENTATION GROUP SIZES ==========\n")

    group_sizes = (
        df.groupby(group_columns)
        .size()
        .reset_index(name="learner_count")
    )

    print(group_sizes.to_string(index=False))

    print("\nGroup size summary:")
    print(group_sizes["learner_count"].describe().round(2))

    # ------------------------------------------------
    # 7. SAVE RESULTS
    # ------------------------------------------------

    df.to_csv(
        PROCESSED_PATH / "lpri_normalization_comparison.csv",
        index=False
    )

    distribution.to_csv(
        PROCESSED_PATH / "lpri_normalization_summary.csv"
    )

    correlation.to_csv(
        PROCESSED_PATH / "lpri_normalization_correlations.csv"
    )

    group_sizes.to_csv(
        PROCESSED_PATH / "lpri_normalization_group_sizes.csv",
        index=False
    )

    print("\n========== ANALYSIS COMPLETED ==========")
    print("Generated four output files in dataset/processed/")


if __name__ == "__main__":
    analyze_normalization()
