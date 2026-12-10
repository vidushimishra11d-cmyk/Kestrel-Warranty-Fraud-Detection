
import pandas as pd

# Location of our assignment datasets
DATA_PATH = "data/"

# Names of the five CSV files
files = [
    "train.csv",
    "test_unlabelled.csv",
    "sample_submission.csv",
    "products.csv",
    "partners.csv"
]

# Inspect each dataset
for filename in files:
    print("\n" + "=" * 60)
    print("FILE:", filename)
    print("=" * 60)

    df = pd.read_csv(DATA_PATH + filename)

    print("\nNumber of rows:", df.shape[0])
    print("Number of columns:", df.shape[1])

    print("\nColumn names:")
    print(df.columns.tolist())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nFirst 5 rows:")
    print(df.head())
