import pandas as pd
import os

# Dataset directory
DATASET_PATH = "dataset/raw/oulad"

print("=" * 60)
print("       UALIF - DATASET EXPLORATION")
print("=" * 60)

# Check whether dataset directory exists
if not os.path.exists(DATASET_PATH):

    print("ERROR: Dataset directory not found.")
    print("Please check the dataset folder location.")

else:

    # Identify CSV files
    csv_files = [
        file for file in os.listdir(DATASET_PATH)
        if file.endswith(".csv")
    ]

    print(f"\nTotal CSV files found: {len(csv_files)}")

    # Inspect each CSV file
    for file in csv_files:

        file_path = os.path.join(DATASET_PATH, file)

        print("\n" + "-" * 60)
        print(f"FILE NAME: {file}")
        print("-" * 60)

        # Read only five records initially
        df = pd.read_csv(file_path, nrows=5)

        print("\nColumns:")
        print(list(df.columns))

        print("\nSample Records:")
        print(df.head())

        print("\nData Types:")
        print(df.dtypes)

print("\n" + "=" * 60)
print("DATASET EXPLORATION COMPLETED")
print("=" * 60)
