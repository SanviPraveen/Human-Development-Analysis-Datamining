import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --------------------------------
# 1. LOAD DATASETS
# --------------------------------

master = pd.read_csv(
    "datasets/human_development_master.csv"
)

trends = pd.read_csv(
    "datasets/human_development_trends.csv"
)

# Create output folder
os.makedirs("analysis/outputs", exist_ok=True)

sns.set_theme(style="whitegrid")

print("\nDATASETS LOADED SUCCESSFULLY!")
print("--------------------------------")

print("Master Dataset:", master.shape)
print("Trends Dataset:", trends.shape)


# --------------------------------
# 2. BASIC STATISTICAL ANALYSIS
# --------------------------------

print("\nMASTER DATASET SUMMARY")
print(master.describe())

print("\nMISSING VALUES")
print(master.isnull().sum())

print("\nAVERAGE HUMAN DEVELOPMENT INDEX")
print(master["HDI_Value"].mean())

print("\nTOP 10 COUNTRIES BY HDI")

top_countries = master.sort_values(
    by="HDI_Value",
    ascending=False
)[["Country", "HDI_Value"]].head(10)

print(top_countries)


# --------------------------------
# 3. HDI DISTRIBUTION
# --------------------------------

plt.figure(figsize=(10, 6))

sns.histplot(
    data=master,
    x="HDI_Value",
    bins=20,
    kde=True
)

plt.title("Distribution of Human Development Index")
plt.xlabel("HDI Value")
plt.ylabel("Number of Countries")

plt.savefig(
    "analysis/outputs/hdi_distribution.png"
)

plt.close()


# --------------------------------
# 4. EDUCATION VS HDI
# --------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=master,
    x="Mean_Years_Schooling",
    y="HDI_Value"
)

plt.title("Education vs Human Development Index")
plt.xlabel("Mean Years of Schooling")
plt.ylabel("HDI Value")

plt.savefig(
    "analysis/outputs/education_vs_hdi.png"
)

plt.close()


# --------------------------------
# 5. INCOME VS HDI
# --------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=master,
    x="GNI_Per_Capita",
    y="HDI_Value"
)

plt.title("Income vs Human Development Index")
plt.xlabel("GNI Per Capita")
plt.ylabel("HDI Value")

plt.savefig(
    "analysis/outputs/income_vs_hdi.png"
)

plt.close()


# --------------------------------
# 6. LIFE EXPECTANCY VS HDI
# --------------------------------

plt.figure(figsize=(10, 6))

sns.scatterplot(
    data=master,
    x="Life_Expectancy",
    y="HDI_Value"
)

plt.title("Life Expectancy vs Human Development Index")
plt.xlabel("Life Expectancy")
plt.ylabel("HDI Value")

plt.savefig(
    "analysis/outputs/life_expectancy_vs_hdi.png"
)

plt.close()


# --------------------------------
# 7. HDI HISTORICAL TREND
# --------------------------------

yearly_hdi = trends.groupby(
    "Year"
)["HDI_Value"].mean().reset_index()

plt.figure(figsize=(10, 6))

sns.lineplot(
    data=yearly_hdi,
    x="Year",
    y="HDI_Value",
    marker="o"
)

plt.title("Average Human Development Trend Over Time")
plt.xlabel("Year")
plt.ylabel("Average HDI")

plt.savefig(
    "analysis/outputs/hdi_trend.png"
)

plt.close()


# --------------------------------
# 8. CORRELATION ANALYSIS
# --------------------------------

correlation_columns = [
    "HDI_Value",
    "Life_Expectancy",
    "Expected_Years_Schooling",
    "Mean_Years_Schooling",
    "GNI_Per_Capita",
    "GDP_Per_Capita",
    "Internet_Users",
    "Electricity_Access",
    "Unemployment"
]

correlation = master[
    correlation_columns
].corr()

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Between Human Development Indicators")

plt.savefig(
    "analysis/outputs/correlation_heatmap.png",
    bbox_inches="tight"
)

plt.close()


# --------------------------------
# 9. SAVE ANALYSIS RESULTS
# --------------------------------

yearly_hdi.to_csv(
    "analysis/outputs/yearly_hdi_summary.csv",
    index=False
)

top_countries.to_csv(
    "analysis/outputs/top_10_hdi_countries.csv",
    index=False
)

print("\nEDA COMPLETED SUCCESSFULLY!")
print("All graphs saved in analysis/outputs/")