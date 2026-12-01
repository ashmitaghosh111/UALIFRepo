import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_PATH = PROJECT_ROOT / "dataset" / "processed"

INPUT_FILE = PROCESSED_PATH / "lpi_method_comparison.csv"

OUTPUT_FILE = PROCESSED_PATH / "lpi_performance_classification.csv"


def load_data():

    df = pd.read_csv(INPUT_FILE)

    print("Learner contexts:", len(df))

    return df


def classify_performance(df):

    methods = [
        "simple_average",
        "weight_adjusted_average",
        "relative_performance_average"
    ]

    for method in methods:

        df[method + "_category"] = pd.cut(
            df[method],
            bins=[-0.001, 40, 60, 80, 100.001],
            labels=[
                "Low",
                "Developing",
                "Good",
                "High"
            ],
            include_lowest=True
        )

    return df


def compare_classifications(df):

    print("\n========== PERFORMANCE CATEGORY DISTRIBUTION ==========")

    for method in [
        "simple_average",
        "weight_adjusted_average",
        "relative_performance_average"
    ]:

        category_column = method + "_category"

        print("\n", method)

        print(
            df[category_column]
            .value_counts(dropna=False)
            .sort_index()
        )

    print("\n========== SIMPLE VS WEIGHTED CLASSIFICATION ==========")

    comparison = pd.crosstab(
        df["simple_average_category"],
        df["weight_adjusted_average_category"],
        margins=True,
        dropna=False
    )

    print(comparison)

    print("\n========== SIMPLE VS RELATIVE CLASSIFICATION ==========")

    comparison_2 = pd.crosstab(
        df["simple_average_category"],
        df["relative_performance_average_category"],
        margins=True,
        dropna=False
    )

    print(comparison_2)


def save_results(df):

    df.to_csv(OUTPUT_FILE, index=False)

    print("\nClassification results saved:")
    print(OUTPUT_FILE)


if __name__ == "__main__":

    df = load_data()

    df = classify_performance(df)

    compare_classifications(df)

    save_results(df)

    print("\nPerformance classification completed successfully.")