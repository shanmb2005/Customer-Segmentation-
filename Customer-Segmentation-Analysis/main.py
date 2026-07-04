from pathlib import Path

from src.data_cleaning import clean_dataset, inspect_dataset, load_dataset
from src.eda import create_eda_plots
from src.model import find_elbow_values, select_features, summarize_clusters, scale_features, train_kmeans
from src.visualization import plot_cluster_summary, plot_customer_segments, plot_elbow_method


def main():
    # Define project paths.
    project_dir = Path(__file__).resolve().parent
    data_path = project_dir / "data" / "Mall_Customers.csv"
    outputs_dir = project_dir / "outputs"
    charts_dir = outputs_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Load the dataset.
    df = load_dataset(data_path)

    # Step 2: Inspect and clean the dataset.
    inspect_dataset(df)
    df = clean_dataset(df)
    print("\nAfter cleaning:")
    print(df.head())

    # Step 3: Create EDA plots.
    create_eda_plots(df, charts_dir)

    # Step 4: Select and scale features.
    features = select_features(df)
    scaled_features = scale_features(features)

    # Step 5: Use the elbow method.
    k_values, inertias = find_elbow_values(scaled_features, max_clusters=10)
    plot_elbow_method(k_values, inertias, charts_dir / "elbow_method.png")

    # Step 6: Train the clustering model.
    clustered_df = train_kmeans(df, scaled_features, n_clusters=5)

    # Step 7: Save the clustered dataset.
    output_csv = outputs_dir / "clustered_customers.csv"
    clustered_df.to_csv(output_csv, index=False)
    print(f"\nSaved clustered data to {output_csv}")

    # Step 8: Create cluster visualizations.
    plot_customer_segments(clustered_df, charts_dir / "customer_segments.png")
    plot_cluster_summary(clustered_df, charts_dir / "cluster_summary.png")

    # Step 9: Print a simple cluster summary.
    summary = summarize_clusters(clustered_df)
    print("\nCluster summary:")
    print(summary)

    print("\nProject completed successfully.")


if __name__ == "__main__":
    main()
