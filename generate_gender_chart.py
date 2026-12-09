import pandas as pd
import matplotlib.pyplot as plt
import mlflow

df = pd.read_csv("data/retail_sales.csv")

grouped = df.groupby(["Product Category", "Gender"])["Quantity"].sum().unstack(fill_value=0)
print(grouped)

plt.figure(figsize=(8, 5))
ax = grouped.plot(kind="bar", color=["#E8A798", "#2A9D8F"], edgecolor="black")

# THIS adds numbers on top of bars like friends
for container in ax.containers:
    ax.bar_label(container, label_type='edge', padding=3)

plt.title("Units Purchased by Gender and Category")
plt.xlabel("Product Category")
plt.ylabel("Units Purchased")
plt.xticks(rotation=0)
plt.legend(title="Gender")
plt.tight_layout()
plt.savefig("gender_category_units_barchart.png")
plt.close()

mlflow.set_experiment("Product_Quantity_Analysis")
with mlflow.start_run(run_name="Gender_and_Category_Quantity_BarCharts"):
    for category in grouped.index:
        for gender in grouped.columns:
            mlflow.log_metric(f"{category}_{gender}_Units", float(grouped.loc[category, gender]))
    mlflow.log_artifact("gender_category_units_barchart.png")

print("Chart saved as gender_category_units_barchart.png")