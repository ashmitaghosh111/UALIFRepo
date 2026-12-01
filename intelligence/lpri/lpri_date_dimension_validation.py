import pandas as pd
from pathlib import Path
from scipy.stats import spearmanr, pearsonr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

PROGRESSION_FILE = (
    PROCESSED_PATH / "lpri_date_level_summary.csv"
)

TREND_FILE = (
    PROCESSED_PATH / "lpri_date_trend_analysis.csv"
)

VOLATILITY_FILE = (
    PROCESSED_PATH / "lpri_date_volatility_analysis.csv"
)

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_date_dimension_correlations.csv"
)


def load_and_merge_data():

    progression = pd.read_csv(PROGRESSION_FILE)
    trend = pd.read_csv(TREND_FILE)
    volatility = pd.read_csv(VOLATILITY_FILE)

    df = progression.merge(
        trend[
            [
                "unified_learner_id",
                "progression_slope_per_day",
                "trend_correlation",
                "r_squared",
                "trend_p_value",
                "trend_status"
            ]
        ],
        on="unified_learner_id",
        how="left"
    )

    df = df.merge(
        volatility,
        on="unified_learner_id",
        how="left",
        suffixes=("", "_volatility")
    )

    return df


def validate_dimensions(df):

    features = [
        "net_progression_change",
        "progression_slope_per_day",
        "improvement_percentage",
        "average_absolute_change",
        "progression_change_std"
    ]

    print("Combined learner contexts:", len(df))

    print("\nFeature availability:")

    print(df[features].notna().sum())

    print("\nSpearman correlation matrix:")

    print(
        df[features]
        .corr(method="spearman")
        .round(3)
    )

    print("\nPearson correlation matrix:")

    print(
        df[features]
        .corr(method="pearson")
        .round(3)
    )

    print("\nPairwise Spearman significance tests:")

    results = []

    for i in range(len(features)):

        for j in range(i + 1, len(features)):

            x = features[i]
            y = features[j]

            pair = df[[x, y]].dropna()

            if len(pair) < 3:
                continue

            correlation, p_value = spearmanr(
                pair[x],
                pair[y]
            )

            results.append({
                "feature_1": x,
                "feature_2": y,
                "sample_size": len(pair),
                "spearman_correlation": correlation,
                "p_value": p_value
            })

    results_df = pd.DataFrame(results)

    print("\nPairwise correlation results:")
    print(results_df.round(4).to_string(index=False))

    return results_df


if __name__ == "__main__":

    data = load_and_merge_data()

    results = validate_dimensions(data)

    results.to_csv(OUTPUT_FILE, index=False)

    print("\nDimension validation saved:")
    print(OUTPUT_FILE)

    print("\nLPrI dimension validation completed.")