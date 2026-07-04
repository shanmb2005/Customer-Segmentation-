from pathlib import Path

import pandas as pd


def load_dataset(file_path):
    """Load the customer dataset from a CSV file."""
    path = Path(file_path)
    return pd.read_csv(path)


def inspect_dataset(df):
    """Print simple dataset information for beginners."""
    print("\nDataset preview:")
    print(df.head())
    print(f"\nShape: {df.shape}")
    print("\nMissing values:")
    print(df.isnull().sum())
    print(f"\nDuplicate rows: {df.duplicated().sum()}")
    print("\nData types:")
    print(df.dtypes)


def clean_dataset(df):
    """Clean the dataset by removing duplicates and fixing column names."""
    df = df.copy()

    # Remove extra whitespace from column names.
    df.columns = [col.strip() for col in df.columns]

    # Remove duplicate rows if any exist.
    df = df.drop_duplicates()

    # Clean text values in the Gender column.
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].astype(str).str.strip()

    # Convert key numeric columns to numeric values.
    numeric_columns = ["Age", "Annual Income (k$)", "Spending Score (1-100)"]
    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    # Drop rows with missing values in important numeric features.
    df = df.dropna(subset=numeric_columns)

    return df
