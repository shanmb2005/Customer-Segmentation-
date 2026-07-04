import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def select_features(df):
    """Choose the columns that will be used for clustering."""
    feature_columns = ["Annual Income (k$)", "Spending Score (1-100)"]
    return df[feature_columns]


def scale_features(features):
    """Standardize the features before clustering."""
    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)
    return scaled_features


def find_elbow_values(scaled_features, max_clusters=10):
    """Calculate inertia values for different cluster counts."""
    inertias = []
    k_values = range(1, max_clusters + 1)

    for k in k_values:
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        model.fit(scaled_features)
        inertias.append(model.inertia_)

    return list(k_values), inertias


def train_kmeans(df, scaled_features, n_clusters=5):
    """Train KMeans and add a Cluster column to the dataset."""
    model = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = model.fit_predict(scaled_features)

    clustered_df = df.copy()
    clustered_df["Cluster"] = labels
    clustered_df["Cluster"] = clustered_df["Cluster"].astype(int)
    return clustered_df


def summarize_clusters(df):
    """Create a simple summary of each customer cluster."""
    summary = (
        df.groupby("Cluster")
        .agg(
            Customers=("CustomerID", "count"),
            Average_Age=("Age", "mean"),
            Average_Income=("Annual Income (k$)", "mean"),
            Average_Spending=("Spending Score (1-100)", "mean"),
        )
        .reset_index()
    )
    return summary
