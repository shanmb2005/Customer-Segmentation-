from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns


def create_eda_plots(df, output_dir):
    """Create basic exploratory plots for the dataset."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x="Gender")
    plt.title("Gender Count")
    plt.tight_layout()
    plt.savefig(output_dir / "gender_count.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Age", bins=20, kde=True)
    plt.title("Age Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "age_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Annual Income (k$)", bins=20, kde=True)
    plt.title("Annual Income Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "income_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x="Spending Score (1-100)", bins=20, kde=True)
    plt.title("Spending Score Distribution")
    plt.tight_layout()
    plt.savefig(output_dir / "spending_score_distribution.png", dpi=300)
    plt.close()

    plt.figure(figsize=(8, 6))
    numeric_df = df[["Age", "Annual Income (k$)", "Spending Score (1-100)"]]
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=300)
    plt.close()
