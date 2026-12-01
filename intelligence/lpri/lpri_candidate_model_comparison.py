import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = (
    PROCESSED_PATH / "lpri_evidence_eligibility.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_candidate_model_scores.csv"
)

SUMMARY_FILE = (
    PROCESSED_PATH / "lpri_candidate_model_summary.csv"
)

CORRELATION_FILE = (
    PROCESSED_PATH / "lpri_candidate_model_correlations.csv"
)


def analyze_candidate_models():

    df = pd.read_csv(INPUT_FILE)

    # Require at least three distinct assessment dates.
    df = df[
        df["distinct_dates"] >= 3
    ].copy()

    # Retain records with both primary dimensions available.
    df = df.dropna(
        subset=[
            "net_progression_change",
            "improvement_percentage"
        ]
    ).copy()

    print("\nLPrI CANDIDATE MODEL COMPARISON")

    print("\nEligible learner contexts:", len(df))

    # --------------------------------------------------
    # MODEL 1: SINGLE-PRIMARY MODEL
    # --------------------------------------------------

    # Higher net progression represents a better result.
    df["single_primary_lpri"] = (
        df["net_progression_change"].rank(pct=True) * 100
    )

    # --------------------------------------------------
    # MODEL 2: EQUAL-WEIGHT MODEL
    # --------------------------------------------------

    # Convert both dimensions to percentile ranks.
    df["progression_percentile"] = (
        df["net_progression_change"].rank(pct=True) * 100
    )

    df["improvement_percentile"] = (
        df["improvement_percentage"].rank(pct=True) * 100
    )

    df["equal_weight_lpri"] = (
        0.5 * df["progression_percentile"]
        +
        0.5 * df["improvement_percentile"]
    )

    # --------------------------------------------------
    # MODEL 3: PCA DATA-DRIVEN MODEL
    # --------------------------------------------------

    features = df[
        [
            "net_progression_change",
            "improvement_percentage"
        ]
    ].to_numpy(dtype=float)

    # Standardize both dimensions.
    means = features.mean(axis=0)
    standard_deviations = features.std(axis=0, ddof=0)

    standardized = (
        features - means
    ) / standard_deviations

    # Calculate covariance matrix.
    covariance = np.cov(
        standardized,
        rowvar=False
    )

    # Eigen decomposition.
    eigenvalues, eigenvectors = np.linalg.eigh(
        covariance
    )

    # Select the principal component with the largest eigenvalue.
    first_component_index = np.argmax(eigenvalues)

    first_component = eigenvectors[
        :,
        first_component_index
    ]

    # Orient the component so higher progression gives
    # a positive contribution.
    if first_component[0] < 0:
        first_component = -first_component

    pca_scores = standardized @ first_component

    # Convert PCA scores to percentile scale.
    df["pca_lpri"] = (
        pd.Series(pca_scores, index=df.index)
        .rank(pct=True) * 100
    )

    explained_variance = (
        eigenvalues[first_component_index]
        / eigenvalues.sum()
    ) * 100

    print("\nPCA COMPONENT INFORMATION")

    print(
        "Progression contribution:",
        round(first_component[0], 4)
    )

    print(
        "Improvement contribution:",
        round(first_component[1], 4)
    )

    print(
        "Variance explained by first component:",
        round(explained_variance, 2),
        "%"
    )

    # --------------------------------------------------
    # MODEL DISTRIBUTION COMPARISON
    # --------------------------------------------------

    model_columns = [
        "single_primary_lpri",
        "equal_weight_lpri",
        "pca_lpri"
    ]

    print("\nMODEL SCORE DISTRIBUTIONS")

    summary_rows = []

    for model in model_columns:

        values = df[model]

        summary_rows.append({

            "model": model,
            "mean": values.mean(),
            "std": values.std(),
            "minimum": values.min(),
            "q1": values.quantile(0.25),
            "median": values.median(),
            "q3": values.quantile(0.75),
            "maximum": values.max()

        })

    summary_df = pd.DataFrame(summary_rows)

    print(
        summary_df.round(3).to_string(index=False)
    )

    # --------------------------------------------------
    # MODEL AGREEMENT
    # --------------------------------------------------

    correlation_rows = []

    pairs = [
        ("single_primary_lpri", "equal_weight_lpri"),
        ("single_primary_lpri", "pca_lpri"),
        ("equal_weight_lpri", "pca_lpri")
    ]

    for model_a, model_b in pairs:

        rho, p_value = spearmanr(
            df[model_a],
            df[model_b]
        )

        correlation_rows.append({

            "model_1": model_a,
            "model_2": model_b,
            "spearman_correlation": rho,
            "p_value": p_value

        })

    correlation_df = pd.DataFrame(correlation_rows)

    print("\nMODEL RANKING AGREEMENT")

    print(
        correlation_df.round(5).to_string(index=False)
    )

    # --------------------------------------------------
    # TOP AND BOTTOM QUARTILE AGREEMENT
    # --------------------------------------------------

    for model in model_columns:

        df[f"{model}_quartile"] = pd.qcut(
            df[model].rank(method="first"),
            q=4,
            labels=[
                "Q1_LOW",
                "Q2",
                "Q3",
                "Q4_HIGH"
            ]
        )

    print("\nTOP-QUARTILE AGREEMENT")

    for model_a, model_b in pairs:

        top_a = set(
            df.loc[
                df[f"{model_a}_quartile"] == "Q4_HIGH",
                "unified_learner_id"
            ]
        )

        top_b = set(
            df.loc[
                df[f"{model_b}_quartile"] == "Q4_HIGH",
                "unified_learner_id"
            ]
        )

        overlap = len(top_a.intersection(top_b))

        overlap_percentage = (
            overlap / len(top_a) * 100
        )

        print(
            f"{model_a} vs {model_b}: "
            f"{overlap} common contexts "
            f"({overlap_percentage:.2f}% of first model's top quartile)"
        )

    # --------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    summary_df.to_csv(
        SUMMARY_FILE,
        index=False
    )

    correlation_df.to_csv(
        CORRELATION_FILE,
        index=False
    )

    print("\nFiles saved:")

    print(OUTPUT_FILE)
    print(SUMMARY_FILE)
    print(CORRELATION_FILE)


if __name__ == "__main__":

    analyze_candidate_models()

    print("\nLPrI candidate model comparison completed.")