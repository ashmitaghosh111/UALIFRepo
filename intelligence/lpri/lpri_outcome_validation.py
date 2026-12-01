import pandas as pd
from pathlib import Path
from scipy.stats import kruskal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

LPRI_FILE = PROCESSED_PATH / "lpri_weight_sensitivity_scores.csv"
PROFILE_FILE = PROCESSED_PATH / "learner_performance_summary.csv"


def analyze_outcome_association():

    print("\n========== LPrI OUTCOME ASSOCIATION ANALYSIS ==========\n")

    # ------------------------------------------------
    # 1. LOAD DATA
    # ------------------------------------------------

    lpri = pd.read_csv(LPRI_FILE)
    profile = pd.read_csv(PROFILE_FILE)

    outcome_data = profile[
        ["unified_learner_id", "final_result"]
    ].copy()

    # Validate uniqueness
    if lpri["unified_learner_id"].duplicated().any():
        raise ValueError("Duplicate learner contexts in LPrI data.")

    if outcome_data["unified_learner_id"].duplicated().any():
        raise ValueError("Duplicate learner contexts in learner profile.")

    # Merge final academic outcomes
    df = lpri.merge(
        outcome_data,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    if df["final_result"].isna().any():
        missing = df["final_result"].isna().sum()
        raise ValueError(
            f"{missing} learner contexts have no final outcome."
        )

    print("Learner contexts analysed:", len(df))
    print("Unique learner contexts:", df["unified_learner_id"].nunique())

    # ------------------------------------------------
    # 2. FINAL OUTCOME DISTRIBUTION
    # ------------------------------------------------

    print("\n========== FINAL OUTCOME DISTRIBUTION ==========\n")

    outcome_counts = (
        df["final_result"]
        .value_counts()
        .rename_axis("final_result")
        .reset_index(name="learner_count")
    )

    outcome_counts["percentage"] = (
        outcome_counts["learner_count"] / len(df) * 100
    )

    print(outcome_counts.round(2).to_string(index=False))

    # ------------------------------------------------
    # 3. LPrI DISTRIBUTION BY FINAL OUTCOME
    # ------------------------------------------------

    print("\n========== LPrI BY FINAL OUTCOME ==========\n")

    outcome_summary = (
        df.groupby("final_result")["lpri_50_50"]
        .agg(
            learner_count="count",
            mean="mean",
            median="median",
            standard_deviation="std",
            minimum="min",
            maximum="max"
        )
        .sort_values("median", ascending=False)
    )

    print(outcome_summary.round(3).to_string())

    # ------------------------------------------------
    # 4. KRUSKAL-WALLIS TEST
    # ------------------------------------------------

    print("\n========== KRUSKAL-WALLIS TEST ==========\n")

    groups = [
        group["lpri_50_50"].dropna().values
        for _, group in df.groupby("final_result")
        if len(group) > 0
    ]

    if len(groups) < 2:
        raise ValueError("At least two outcome groups are required.")

    statistic, p_value = kruskal(*groups)

    total_n = sum(len(group) for group in groups)
    number_of_groups = len(groups)

    epsilon_squared = (
        statistic - number_of_groups + 1
    ) / (
        total_n - number_of_groups
    )

    epsilon_squared = max(0, epsilon_squared)

    print("Kruskal-Wallis H statistic:", round(statistic, 4))
    print("P-value:", f"{p_value:.8g}")
    print("Effect size (epsilon squared):", round(epsilon_squared, 5))

    # ------------------------------------------------
    # 5. OUTCOME DISTRIBUTION BY COURSE MODULE
    # ------------------------------------------------

    print("\n========== OUTCOME COUNTS BY COURSE MODULE ==========\n")

    module_outcomes = pd.crosstab(
        df["code_module"],
        df["final_result"]
    )

    print(module_outcomes.to_string())

    # ------------------------------------------------
    # 6. SAVE RESULTS
    # ------------------------------------------------

    df.to_csv(
        PROCESSED_PATH / "lpri_outcome_validation_data.csv",
        index=False
    )

    outcome_counts.to_csv(
        PROCESSED_PATH / "lpri_outcome_distribution.csv",
        index=False
    )

    outcome_summary.to_csv(
        PROCESSED_PATH / "lpri_outcome_summary.csv"
    )

    module_outcomes.to_csv(
        PROCESSED_PATH / "lpri_outcome_by_module.csv"
    )

    print("\n========== ANALYSIS COMPLETED ==========")

    print("Four output files saved in dataset/processed/")

    print(
        "\nResearch caution: final_result is derived from academic "
        "assessment outcomes. Its association with LPrI is exploratory "
        "and does not establish independent predictive validity."
    )


if __name__ == "__main__":
    analyze_outcome_association()