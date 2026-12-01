import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpri_date_level_features.csv"

OUTPUT_FILE = (
    PROCESSED_PATH / "lpri_date_volatility_analysis.csv"
)


def analyse_volatility(df):

    results = []

    for learner_id, group in df.groupby("unified_learner_id"):

        group = group.sort_values("date")

        changes = group["progression_change"].dropna()

        if len(changes) == 0:
            continue

        results.append({
            "unified_learner_id": learner_id,
            "distinct_dates": group["date"].nunique(),
            "transition_count": len(changes),
            "average_absolute_change": changes.abs().mean(),
            "progression_change_std": changes.std(),
            "improvement_count": (changes > 0).sum(),
            "decline_count": (changes < 0).sum(),
            "unchanged_count": (changes == 0).sum(),
            "improvement_percentage": (
                (changes > 0).mean() * 100
            ),
            "decline_percentage": (
                (changes < 0).mean() * 100
            )
        })

    result = pd.DataFrame(results)

    print("Learner contexts analysed:", len(result))

    print("\nTransition evidence distribution:")
    print(result["transition_count"].describe().round(2))

    print("\nAverage absolute progression change:")
    print(result["average_absolute_change"].describe().round(2))

    print("\nProgression change standard deviation:")
    print(result["progression_change_std"].describe().round(2))

    print("\nImprovement percentage:")
    print(result["improvement_percentage"].describe().round(2))

    print("\nDecline percentage:")
    print(result["decline_percentage"].describe().round(2))

    print("\nContexts with at least two transitions:")
    print((result["transition_count"] >= 2).sum())

    return result


if __name__ == "__main__":

    df = pd.read_csv(INPUT_FILE)

    result = analyse_volatility(df)

    result.to_csv(OUTPUT_FILE, index=False)

    print("\nDate-level volatility analysis saved:")
    print(OUTPUT_FILE)

    print("\nDate-level volatility analysis completed.")