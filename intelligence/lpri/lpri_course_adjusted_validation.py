import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr, kruskal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

LPRI_FILE = PROCESSED_PATH / "lpri_weight_sensitivity_scores.csv"
PROFILE_FILE = PROCESSED_PATH / "learner_performance_summary.csv"


def calculate_effect_size(h_statistic, sample_size, group_count):

    if sample_size <= group_count:
        return np.nan

    value = (
        h_statistic - group_count + 1
    ) / (
        sample_size - group_count
    )

    return max(0, value)


def analyze_course_adjusted_validation():

    print("\n========== COURSE-ADJUSTED LPrI VALIDATION ==========\n")

    # ------------------------------------------------
    # 1. LOAD AND MERGE DATA
    # ------------------------------------------------

    lpri = pd.read_csv(LPRI_FILE)

    profile = pd.read_csv(PROFILE_FILE)

    outcome_data = profile[
        [
            "unified_learner_id",
            "final_result"
        ]
    ].copy()

    if lpri["unified_learner_id"].duplicated().any():
        raise ValueError("Duplicate learner contexts in LPrI data.")

    if outcome_data["unified_learner_id"].duplicated().any():
        raise ValueError("Duplicate learner contexts in profile.")

    df = lpri.merge(
        outcome_data,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    required = [
        "lpri_50_50",
        "code_module",
        "code_presentation",
        "final_result"
    ]

    if df[required].isna().any().any():
        raise ValueError("Missing values in required analysis columns.")

    print("Total learner contexts:", len(df))
    print("Unique learner contexts:", df["unified_learner_id"].nunique())

    group_columns = [
        "code_module",
        "code_presentation"
    ]

    # ------------------------------------------------
    # 2. OUTCOME DISTRIBUTION WITHIN EACH GROUP
    # ------------------------------------------------

    print("\n========== COURSE-PRESENTATION OUTCOME DISTRIBUTION ==========\n")

    outcome_counts = pd.crosstab(
        [df["code_module"], df["code_presentation"]],
        df["final_result"]
    )

    outcome_percentages = outcome_counts.div(
        outcome_counts.sum(axis=1),
        axis=0
    ) * 100

    print("\nOutcome counts:")
    print(outcome_counts.to_string())

    print("\nOutcome percentages:")
    print(outcome_percentages.round(2).to_string())

    # ------------------------------------------------
    # 3. MEDIAN LPrI BY OUTCOME WITHIN EACH GROUP
    # ------------------------------------------------

    print("\n========== MEDIAN LPrI BY OUTCOME ==========\n")

    median_table = df.pivot_table(
        index=group_columns,
        columns="final_result",
        values="lpri_50_50",
        aggfunc="median"
    )

    print(median_table.round(3).to_string())

    mean_table = df.pivot_table(
        index=group_columns,
        columns="final_result",
        values="lpri_50_50",
        aggfunc="mean"
    )

    print("\nMean LPrI by outcome:")
    print(mean_table.round(3).to_string())

    # ------------------------------------------------
    # 4. WITHIN-GROUP SPEARMAN ASSOCIATION
    # ------------------------------------------------

    print("\n========== WITHIN-GROUP ORDINAL ASSOCIATION ==========\n")

    # Withdrawn is excluded because it is not an ordinal
    # academic achievement category.
    achievement = df[
        df["final_result"].isin(
            ["Fail", "Pass", "Distinction"]
        )
    ].copy()

    outcome_mapping = {
        "Fail": 0,
        "Pass": 1,
        "Distinction": 2
    }

    achievement["outcome_ordinal"] = (
        achievement["final_result"].map(outcome_mapping)
    )

    association_results = []

    for (module, presentation), group in achievement.groupby(group_columns):

        if (
            group["outcome_ordinal"].nunique() < 2
            or group["lpri_50_50"].nunique() < 2
        ):
            rho = np.nan
            p_value = np.nan
        else:
            rho, p_value = spearmanr(
                group["lpri_50_50"],
                group["outcome_ordinal"]
            )

        association_results.append({
            "code_module": module,
            "code_presentation": presentation,
            "learner_count": len(group),
            "outcome_categories": group["final_result"].nunique(),
            "spearman_rho": rho,
            "p_value": p_value
        })

    association_table = pd.DataFrame(association_results)

    print(
        association_table.round(5).to_string(index=False)
    )

    # ------------------------------------------------
    # 5. WITHIN-GROUP KRUSKAL-WALLIS TEST
    # ------------------------------------------------

    print("\n========== WITHIN-GROUP KRUSKAL-WALLIS TEST ==========\n")

    kruskal_results = []

    for (module, presentation), group in achievement.groupby(group_columns):

        outcome_groups = [
            group.loc[
                group["final_result"] == outcome,
                "lpri_50_50"
            ].dropna().values
            for outcome in ["Fail", "Pass", "Distinction"]
        ]

        valid_groups = [
            values for values in outcome_groups
            if len(values) > 0
        ]

        if len(valid_groups) >= 2:

            h_stat, p_value = kruskal(*valid_groups)

            effect_size = calculate_effect_size(
                h_stat,
                sum(len(values) for values in valid_groups),
                len(valid_groups)
            )

        else:
            h_stat = np.nan
            p_value = np.nan
            effect_size = np.nan

        kruskal_results.append({
            "code_module": module,
            "code_presentation": presentation,
            "achievement_sample_size": len(group),
            "h_statistic": h_stat,
            "p_value": p_value,
            "epsilon_squared": effect_size
        })

    kruskal_table = pd.DataFrame(kruskal_results)

    print(kruskal_table.round(6).to_string(index=False))

    # ------------------------------------------------
    # 6. OVERALL WITHIN-COURSE-PRESENTATION ASSOCIATION
    # ------------------------------------------------

    print("\n========== POOLED WITHIN-GROUP ASSOCIATION ==========\n")

    # Rank LPrI and ordinal outcome separately within each
    # module-presentation group. This removes between-group
    # differences before calculating the pooled association.

    achievement["lpri_within_group_rank"] = (
        achievement.groupby(group_columns)["lpri_50_50"]
        .rank(pct=True)
    )

    achievement["outcome_within_group_rank"] = (
        achievement.groupby(group_columns)["outcome_ordinal"]
        .rank(pct=True)
    )

    pooled_rho, pooled_p = spearmanr(
        achievement["lpri_within_group_rank"],
        achievement["outcome_within_group_rank"]
    )

    print("Learners included:", len(achievement))
    print("Pooled within-group Spearman correlation:", round(pooled_rho, 5))
    print("P-value:", f"{pooled_p:.8g}")

    # ------------------------------------------------
    # 7. SAVE RESULTS
    # ------------------------------------------------

    outcome_counts.to_csv(
        PROCESSED_PATH / "lpri_course_outcome_counts.csv"
    )

    outcome_percentages.to_csv(
        PROCESSED_PATH / "lpri_course_outcome_percentages.csv"
    )

    median_table.to_csv(
        PROCESSED_PATH / "lpri_course_outcome_medians.csv"
    )

    mean_table.to_csv(
        PROCESSED_PATH / "lpri_course_outcome_means.csv"
    )

    association_table.to_csv(
        PROCESSED_PATH / "lpri_course_spearman_results.csv",
        index=False
    )

    kruskal_table.to_csv(
        PROCESSED_PATH / "lpri_course_kruskal_results.csv",
        index=False
    )

    print("\n========== ANALYSIS COMPLETED ==========")

    print("Six output files saved in dataset/processed/")

    print(
        "\nResearch caution: final_result is derived from academic "
        "assessment outcomes. These analyses demonstrate association, "
        "not independent predictive validity or causation."
    )


if __name__ == "__main__":
    analyze_course_adjusted_validation()