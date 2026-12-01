import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_normalization_comparison.csv"


def analyze_weight_sensitivity():

    print("\n========== LPrI WEIGHT SENSITIVITY ANALYSIS ==========\n")

    # Load normalized progression dimensions
    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "unified_learner_id",
        "presentation_net_rank",
        "presentation_improvement_rank",
        "code_module",
        "code_presentation"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df[required_columns].isna().any().any():
        raise ValueError("Missing values found in required columns.")

    print("Records loaded:", len(df))
    print("Unique learner contexts:", df["unified_learner_id"].nunique())

    # ------------------------------------------------
    # 1. TEST WEIGHT COMBINATIONS
    # ------------------------------------------------

    weight_combinations = {
        "50_50": (0.50, 0.50),
        "60_40": (0.60, 0.40),
        "70_30": (0.70, 0.30),
        "40_60": (0.40, 0.60),
        "30_70": (0.30, 0.70)
    }

    score_columns = []

    for name, (net_weight, improvement_weight) in weight_combinations.items():

        column = f"lpri_{name}"

        df[column] = (
            net_weight * df["presentation_net_rank"]
            + improvement_weight * df["presentation_improvement_rank"]
        )

        score_columns.append(column)

    # ------------------------------------------------
    # 2. DISTRIBUTION ANALYSIS
    # ------------------------------------------------

    print("\n========== SCORE DISTRIBUTIONS ==========\n")

    distribution = df[score_columns].describe().T

    print(distribution.round(3).to_string())

    # ------------------------------------------------
    # 3. SPEARMAN RANK CORRELATION
    # ------------------------------------------------

    print("\n========== RANK CORRELATION ==========\n")

    correlation = df[score_columns].corr(method="spearman")

    print(correlation.round(4).to_string())

    # ------------------------------------------------
    # 4. TOP QUARTILE COMPARISON
    # ------------------------------------------------

    print("\n========== TOP QUARTILE AGREEMENT ==========\n")

    baseline = "lpri_50_50"

    df["baseline_top_quartile"] = (
        df[baseline] >= df[baseline].quantile(0.75)
    )

    baseline_count = df["baseline_top_quartile"].sum()

    for column in score_columns:

        if column == baseline:
            continue

        candidate_top = (
            df[column] >= df[column].quantile(0.75)
        )

        overlap = (
            df["baseline_top_quartile"] & candidate_top
        ).sum()

        agreement = overlap / baseline_count * 100

        print(f"\n{baseline} vs {column}")
        print("Overlapping learners:", overlap)
        print("Baseline top quartile:", baseline_count)
        print("Candidate top quartile:", candidate_top.sum())
        print("Top quartile agreement:", round(agreement, 2), "%")

    # ------------------------------------------------
    # 5. RANK DIFFERENCE ANALYSIS
    # ------------------------------------------------

    print("\n========== RANK DIFFERENCE FROM BASELINE ==========\n")

    baseline_rank = df[baseline].rank(method="average")

    rank_results = []

    for column in score_columns:

        candidate_rank = df[column].rank(method="average")

        difference = (candidate_rank - baseline_rank).abs()

        rank_results.append({
            "weight_combination": column,
            "mean_absolute_rank_difference": difference.mean(),
            "median_absolute_rank_difference": difference.median(),
            "maximum_rank_difference": difference.max()
        })

    rank_comparison = pd.DataFrame(rank_results)

    print(rank_comparison.round(2).to_string(index=False))

    # ------------------------------------------------
    # 6. SAVE RESULTS
    # ------------------------------------------------

    df.to_csv(
        PROCESSED_PATH / "lpri_weight_sensitivity_scores.csv",
        index=False
    )

    distribution.to_csv(
        PROCESSED_PATH / "lpri_weight_sensitivity_distribution.csv"
    )

    correlation.to_csv(
        PROCESSED_PATH / "lpri_weight_sensitivity_correlations.csv"
    )

    rank_comparison.to_csv(
        PROCESSED_PATH / "lpri_weight_sensitivity_rank_changes.csv",
        index=False
    )

    print("\n========== ANALYSIS COMPLETED ==========")

    print("Four output files generated in dataset/processed/")


if __name__ == "__main__":
    analyze_weight_sensitivity()