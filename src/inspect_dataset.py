import pandas as pd
import numpy as np

file_path = "data/Raw/final_df.csv"

print("Starting FlowGuard Dataset Inspection...")

# Read a small sample
sample = pd.read_csv(file_path, nrows=5, low_memory=False)

print("\n1. FIRST 5 ROWS")
print(sample)

print("\n2. COLUMN NAMES")
print(sample.columns.tolist())

# Initialize statistics
total_rows = 0
missing_values = pd.Series(0, index=sample.columns)
infinite_values = pd.Series(0, index=sample.columns)
label_counts = {}
day_counts = {}

# Process dataset in chunks
for chunk in pd.read_csv(
    file_path,
    chunksize=100000,
    low_memory=False
):

    total_rows += len(chunk)

    # Missing values
    missing_values += chunk.isnull().sum()

    # Infinite values
    numeric_cols = chunk.select_dtypes(include=np.number).columns

    infinite_values[numeric_cols] += np.isinf(
        chunk[numeric_cols]
    ).sum()

    # Label distribution
    if "Label" in chunk.columns:
        counts = chunk["Label"].value_counts().to_dict()

        for key, value in counts.items():
            label_counts[key] = label_counts.get(key, 0) + value

    # Day distribution
    if "Day" in chunk.columns:
        counts = chunk["Day"].value_counts().to_dict()

        for key, value in counts.items():
            day_counts[key] = day_counts.get(key, 0) + value

    print(f"Processed {total_rows:,} rows")

print("\n" + "=" * 50)

print("\n3. DATASET INFORMATION")
print("Total Rows:", total_rows)
print("Total Columns:", len(sample.columns))
print("Column Names:", list(sample.columns))

print("\n4. MISSING VALUES")
print(missing_values[missing_values > 0])

print("\n5. INFINITE VALUES")
print(infinite_values[infinite_values > 0])

print("\n6. LABEL DISTRIBUTION")
print(label_counts)

print("\n7. DAY DISTRIBUTION")
print(day_counts)

print("\n8. DATA TYPES")
print(sample.dtypes)

print("\nDataset inspection completed!")