import pandas as pd
import numpy as np

from pathlib import Path
from scipy.stats import spearmanr


# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

LPRI_FILE = (
    PROCESSED_PATH / "lpri_weight_sensitivity_scores.csv"
)

PERFORMANCE_FILE = (
    PROCESSED_PATH / "learner_performance_summary.csv"
)

OUTPUT_BH = (
    PROCESSED_PATH / "lpri_multiple_testing_correction.csv"
)

OUTPUT_WEIGHT = (
    PROCESSED_PATH / "lpri_robustness_weight_comparison.csv"
)

OUTPUT_BOOTSTRAP = (
    PROCESSED_PATH / "lpri_bootstrap_confidence_interval.csv"
)


# ============================================================
# 2. BENJAMINI-HOCHBERG MULTIPLE TESTING CORRECTION
# ============================================================

def benjamini_hochberg(p_values):

    p_values = np.asarray(p_values, dtype=float)

    n = len(p_values)

    order = np.argsort(p_values)

    sorted_p = p_values[order]

    adjusted_sorted = (
        sorted_p * n / np.arange(1, n + 1)
    )

    adjusted_sorted = np.minimum.accumulate(
        adjusted_sorted[::-1]
    )[::-1]

    adjusted_sorted = np.minimum(
        adjusted_sorted, 1.0
    )

    adjusted = np.empty(n)

    adjusted[order] = adjusted_sorted

    return adjusted


# ============================================================
# 3. LOAD AND MERGE DATASETS
# ============================================================

def load_and_merge_data():

    print("\n========== LOADING DATASETS ==========")

    if not LPRI_FILE.exists():

        raise FileNotFoundError(
            f"LPrI file not found: {LPRI_FILE}"
        )

    if not PERFORMANCE_FILE.exists():

        raise FileNotFoundError(
            f"Performance file not found: {PERFORMANCE_FILE}"
        )

    lpri_df = pd.read_csv(LPRI_FILE)

    performance_df = pd.read_csv(
        PERFORMANCE_FILE
    )

    print(
        "LPrI records:",
        len(lpri_df)
    )

    print(
        "Performance records:",
        len(performance_df)
    )

    # Validate identifier columns

    if "unified_learner_id" not in lpri_df.columns:

        raise ValueError(
            "unified_learner_id missing from LPrI dataset"
        )

    if "unified_learner_id" not in performance_df.columns:

        raise ValueError(
            "unified_learner_id missing from performance dataset"
        )

    if "final_result" not in performance_df.columns:

        raise ValueError(
            "final_result missing from performance dataset"
        )

    # Check uniqueness before merging

    if lpri_df["unified_learner_id"].duplicated().any():

        raise ValueError(
            "Duplicate learner IDs found in LPrI dataset"
        )

    if performance_df[
        "unified_learner_id"
    ].duplicated().any():

        raise ValueError(
            "Duplicate learner IDs found in performance dataset"
        )

    # Extract academic outcome

    outcome_df = performance_df[
        [
            "unified_learner_id",
            "final_result"
        ]
    ].copy()

    # Merge academic outcomes

    df = lpri_df.merge(
        outcome_df,
        on="unified_learner_id",
        how="left",
        validate="one_to_one"
    )

    print(
        "\nMerged learner contexts:",
        len(df)
    )

    print(
        "\nFinal result distribution:"
    )

    print(
        df["final_result"].value_counts(
            dropna=False
        )
    )

    return df


# ============================================================
# 4. PREPARE ACHIEVEMENT DATA
# ============================================================

def prepare_analysis_data(df):

    print(
        "\n========== PREPARING ANALYSIS DATA =========="
    )

    required_columns = [

        "unified_learner_id",

        "code_module",

        "code_presentation",

        "final_result",

        "lpri_50_50",

        "lpri_60_40",

        "lpri_40_60"

    ]

    missing_columns = [

        column

        for column in required_columns

        if column not in df.columns

    ]

    if missing_columns:

        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Achievement outcome mapping

    outcome_mapping = {

        "Fail": 0,

        "Pass": 1,

        "Distinction": 2

    }

    df["outcome_ordinal"] = (
        df["final_result"].map(outcome_mapping)
    )

    # Withdrawn and missing outcomes excluded

    analysis_df = df.dropna(
        subset=[
            "outcome_ordinal",
            "lpri_50_50",
            "lpri_60_40",
            "lpri_40_60"
        ]
    ).copy()

    analysis_df["outcome_ordinal"] = (
        analysis_df["outcome_ordinal"].astype(int)
    )

    print(
        "Learners included:",
        len(analysis_df)
    )

    print(
        "Excluded records:",
        len(df) - len(analysis_df)
    )

    return analysis_df


# ============================================================
# 5. CALCULATE COURSE-LEVEL SPEARMAN CORRELATION
# ============================================================

def calculate_course_correlations(
    data,
    score_column
):

    results = []

    for (
        module,
        presentation
    ), group in data.groupby(
        [
            "code_module",
            "code_presentation"
        ]
    ):

        group = group.dropna(
            subset=[
                score_column,
                "outcome_ordinal"
            ]
        )

        if len(group) < 3:

            continue

        if group[score_column].nunique() < 2:

            continue

        rho, p_value = spearmanr(
            group[score_column],
            group["outcome_ordinal"]
        )

        results.append({

            "code_module": module,

            "code_presentation": presentation,

            "learner_count": len(group),

            "spearman_rho": rho,

            "p_value": p_value

        })

    return pd.DataFrame(results)


# ============================================================
# 6. POOLED WITHIN-COURSE ASSOCIATION
# ============================================================

def calculate_pooled_correlation(
    data,
    score_column
):

    temp = data.dropna(
        subset=[
            score_column,
            "outcome_ordinal"
        ]
    ).copy()

    # Rank LPrI within each course presentation

    temp["score_rank"] = temp.groupby(
        [
            "code_module",
            "code_presentation"
        ]
    )[score_column].rank(
        method="average",
        pct=True
    )

    # Rank academic outcomes within each course presentation

    temp["outcome_rank"] = temp.groupby(
        [
            "code_module",
            "code_presentation"
        ]
    )["outcome_ordinal"].rank(
        method="average",
        pct=True
    )

    rho, p_value = spearmanr(
        temp["score_rank"],
        temp["outcome_rank"]
    )

    return len(temp), rho, p_value


# ============================================================
# 7. BENJAMINI-HOCHBERG CORRECTION
# ============================================================

def perform_multiple_testing_correction(
    data
):

    print(
        "\n========== BENJAMINI-HOCHBERG CORRECTION =========="
    )

    results = calculate_course_correlations(
        data,
        "lpri_50_50"
    )

    if results.empty:

        raise ValueError(
            "No valid course-level correlation results"
        )

    results["adjusted_p_value"] = (
        benjamini_hochberg(
            results["p_value"]
        )
    )

    results["significant_before_correction"] = (
        results["p_value"] < 0.05
    )

    results["significant_after_correction"] = (
        results["adjusted_p_value"] < 0.05
    )

    results = results.sort_values(
        "adjusted_p_value"
    )

    results.to_csv(
        OUTPUT_BH,
        index=False
    )

    print(
        results.to_string(index=False)
    )

    print(
        "\nSignificant before correction:",
        results[
            "significant_before_correction"
        ].sum()
    )

    print(
        "Significant after correction:",
        results[
            "significant_after_correction"
        ].sum()
    )

    return results


# ============================================================
# 8. WEIGHT SENSITIVITY ANALYSIS
# ============================================================

def perform_weight_sensitivity_analysis(
    data
):

    print(
        "\n========== WEIGHT SENSITIVITY ANALYSIS =========="
    )

    baseline_column = "lpri_50_50"

    # Baseline ranking within course presentation

    baseline_rank = data.groupby(
        [
            "code_module",
            "code_presentation"
        ]
    )[baseline_column].rank(
        method="average",
        pct=True
    )

    baseline_top = baseline_rank >= 0.75

    weight_columns = [

        "lpri_50_50",

        "lpri_60_40",

        "lpri_40_60"

    ]

    results = []

    for column in weight_columns:

        learner_count, rho, p_value = (
            calculate_pooled_correlation(
                data,
                column
            )
        )

        current_rank = data.groupby(
            [
                "code_module",
                "code_presentation"
            ]
        )[column].rank(
            method="average",
            pct=True
        )

        current_top = current_rank >= 0.75

        # Rank agreement with baseline

        rank_correlation, _ = spearmanr(
            baseline_rank,
            current_rank
        )

        # Top quartile overlap

        overlap = (
            baseline_top & current_top
        ).sum()

        baseline_count = baseline_top.sum()

        overlap_percentage = (

            overlap / baseline_count * 100

            if baseline_count > 0

            else np.nan

        )

        results.append({

            "lpri_method": column,

            "learner_count": learner_count,

            "pooled_within_group_rho": rho,

            "p_value": p_value,

            "rank_correlation_with_baseline": (
                rank_correlation
            ),

            "top_quartile_overlap_count": overlap,

            "top_quartile_overlap_percentage": (
                overlap_percentage
            )

        })

    result_df = pd.DataFrame(results)

    result_df.to_csv(
        OUTPUT_WEIGHT,
        index=False
    )

    print(
        result_df.to_string(index=False)
    )

    return result_df


# ============================================================
# 9. STRATIFIED BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def bootstrap_pooled_correlation(
    data,
    score_column,
    iterations=1000
):

    print(
        "\n========== STRATIFIED BOOTSTRAP =========="
    )

    rng = np.random.default_rng(42)

    groups = [

        group.copy()

        for _, group in data.groupby(
            [
                "code_module",
                "code_presentation"
            ]
        )

    ]

    bootstrap_values = []

    for iteration in range(iterations):

        sampled_groups = []

        for group in groups:

            # Sample learners with replacement
            # within each course-presentation group

            indices = rng.integers(
                0,
                len(group),
                size=len(group)
            )

            sampled_group = group.iloc[
                indices
            ].copy()

            sampled_groups.append(
                sampled_group
            )

        sample = pd.concat(
            sampled_groups,
            ignore_index=True
        )

        # Recalculate ranks in each bootstrap sample

        sample["score_rank"] = sample.groupby(
            [
                "code_module",
                "code_presentation"
            ]
        )[score_column].rank(
            method="average",
            pct=True
        )

        sample["outcome_rank"] = sample.groupby(
            [
                "code_module",
                "code_presentation"
            ]
        )["outcome_ordinal"].rank(
            method="average",
            pct=True
        )

        rho, _ = spearmanr(
            sample["score_rank"],
            sample["outcome_rank"]
        )

        if np.isfinite(rho):

            bootstrap_values.append(rho)

        if (iteration + 1) % 200 == 0:

            print(
                f"Bootstrap iteration: {iteration + 1}/{iterations}"
            )

    if len(bootstrap_values) == 0:

        raise ValueError(
            "No valid bootstrap correlations generated"
        )

    lower = np.percentile(
        bootstrap_values,
        2.5
    )

    upper = np.percentile(
        bootstrap_values,
        97.5
    )

    learner_count, pooled_rho, pooled_p = (
        calculate_pooled_correlation(
            data,
            score_column
        )
    )

    result = pd.DataFrame([{

        "learner_count": learner_count,

        "pooled_spearman_rho": pooled_rho,

        "p_value": pooled_p,

        "confidence_level": "95%",

        "confidence_interval_lower": lower,

        "confidence_interval_upper": upper,

        "successful_bootstrap_iterations": (
            len(bootstrap_values)
        )

    }])

    result.to_csv(
        OUTPUT_BOOTSTRAP,
        index=False
    )

    print(
        "\nBootstrap result:"
    )

    print(
        result.to_string(index=False)
    )

    return result


# ============================================================
# 10. MAIN EXECUTION
# ============================================================

def main():

    print(
        "\n================================================"
    )

    print(
        "       UALIF - LPrI ROBUSTNESS VALIDATION"
    )

    print(
        "================================================"
    )

    # Step 1: Load and merge datasets

    df = load_and_merge_data()

    # Step 2: Prepare data

    analysis_df = prepare_analysis_data(df)

    # Step 3: Multiple testing correction

    bh_results = (
        perform_multiple_testing_correction(
            analysis_df
        )
    )

    # Step 4: Weight sensitivity

    weight_results = (
        perform_weight_sensitivity_analysis(
            analysis_df
        )
    )

    # Step 5: Bootstrap confidence interval

    bootstrap_results = (
        bootstrap_pooled_correlation(
            analysis_df,
            "lpri_50_50",
            iterations=1000
        )
    )

    # Step 6: Final summary

    print(
        "\n================================================"
    )

    print(
        "       ROBUSTNESS VALIDATION COMPLETED"
    )

    print(
        "================================================"
    )

    print(
        "\nOutput files generated:"
    )

    print(
        "\n1. lpri_multiple_testing_correction.csv"
    )

    print(
        "2. lpri_robustness_weight_comparison.csv"
    )

    print(
        "3. lpri_bootstrap_confidence_interval.csv"
    )

    print(
        "\nAll files saved in:"
    )

    print(
        PROCESSED_PATH
    )

    print(
        "\nResearch interpretation:"
    )

    print(
        "These analyses evaluate statistical association "
        "and sensitivity of LPrI."
    )

    print(
        "They do not establish independent predictive "
        "validity or causation."
    )


# ============================================================
# 11. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
