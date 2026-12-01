import os
import csv

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_PATH = os.path.join(PROJECT_ROOT, "dataset", "processed")

print("\n" + "=" * 80)
print("UALIF - UNIFIED LEARNER INTELLIGENCE INTEGRATION")
print("INDEX OUTPUT FILE INSPECTION")
print("=" * 80)

prefixes = ("lpi", "lpri", "lei", "lci")
target_files = [
    "unified_learner_profile.csv"
]

for filename in os.listdir(PROCESSED_PATH):
    if filename.lower().startswith(prefixes) and filename.lower().endswith(".csv"):
        target_files.append(filename)

target_files = sorted(set(target_files))

for filename in target_files:
    file_path = os.path.join(PROCESSED_PATH, filename)

    print("\n" + "-" * 80)
    print(f"FILE: {filename}")

    try:
        with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
            reader = csv.reader(file)
            headers = next(reader, [])

            print("COLUMNS:")
            for column in headers:
                print(f"  - {column}")

            print("\nSAMPLE RECORDS:")
            for i, row in enumerate(reader):
                if i == 2:
                    break
                print(dict(zip(headers, row)))

    except Exception as error:
        print(f"Could not inspect file: {error}")

print("\n" + "=" * 80)
print("INSPECTION COMPLETED")
print("=" * 80)
