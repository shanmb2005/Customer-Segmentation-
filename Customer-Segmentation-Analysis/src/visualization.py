from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def plot_elbow_method(k_values, inertias, output_path):
    """Save the elbow curve for choosing the number of clusters."""
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, inertias, marker="o", color="royalblue")
    plt.title("Elbow Method")
    plt.xlabel("Number of Clusters")
    plt.ylabel("Inertia")
    plt.xticks(k_values)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_customer_segments(df, output_path):
    """Visualize the clusters on an income vs spending scatter plot."""
    plt.figure(figsize=(8, 6))
    sns.scatterplot(
        data=df,
        x="Annual Income (k$)",
        y="Spending Score (1-100)",
        hue="Cluster",
        palette="Set2",
        s=90,
    )
    plt.title("Customer Segments")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_cluster_summary(df, output_path):
    """Show the average income and spending score by cluster."""
    summary = (
        df.groupby("Cluster")
        .agg(
            Average_Income=("Annual Income (k$)", "mean"),
            Average_Spending=("Spending Score (1-100)", "mean"),
        )
        .reset_index()
    )

    plt.figure(figsize=(8, 5))
    sns.barplot(data=summary, x="Cluster", y="Average_Income", color="skyblue", label="Income")
    sns.barplot(data=summary, x="Cluster", y="Average_Spending", color="salmon", alpha=0.7, label="Spending")
    plt.title("Cluster-wise Average Income and Spending")
    plt.xlabel("Cluster")
    plt.ylabel("Average Value")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
