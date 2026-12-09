import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow

# 1. Start MLflow Tracking
mlflow.set_experiment("Total_Amount_By_Category")

with mlflow.start_run(run_name="BarChart_Run"):
    # 2. Load Dataset
    df = pd.read_csv("data/retail_sales.csv")
    mlflow.log_param("row_count", len(df))

    # 3. Aggregate Total Amount per Product Category
    summary = (
        df.groupby("Product Category")["Total Amount"]
        .sum()
        .reset_index()
        .sort_values(by="Total Amount", ascending=False)
    )

    # Log each category's Total Amount as an MLflow metric
    for _, row in summary.iterrows():
        mlflow.log_metric(f"{row['Product Category']}_Total_Amount", row["Total Amount"])

    # 4. Generate the Bar Chart
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(
        data=summary,
        x="Product Category",
        y="Total Amount",
        hue="Product Category",
        palette="Blues_d",
        legend=False
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="$%.0f", padding=4, fontweight="bold")

    plt.title("Total Amount by Product Category", fontsize=14, fontweight="bold")
    plt.xlabel("Product Category", fontsize=12)
    plt.ylabel("Total Amount ($)", fontsize=12)
    plt.ylim(0, summary["Total Amount"].max() * 1.15)
    plt.tight_layout()

    # 5. Save & Log Chart Artifact
    chart_file = "total_amount_barchart.png"
    plt.savefig(chart_file, dpi=300)
    mlflow.log_artifact(chart_file)
    plt.close()

    print(summary.to_string(index=False))