import pandas as pd
import os

# 1. Load Excel file
file_path = "datasets/HDR26_Statistical_Annex_HDI_Trends_Table.xlsx"

df = pd.read_excel(file_path, header=None)

print("Original dataset shape:", df.shape)

# 2. Select only country rows
# Column 0 contains numerical HDI ranks
df = df[pd.to_numeric(df[0], errors="coerce").notna()].copy()

# 3. Select useful columns
selected_columns = [
    0, 1, 2, 4, 6, 8, 10, 12, 14, 16,
    18, 20, 22, 24, 26
]

clean_df = df[selected_columns].copy()

# 4. Rename columns
clean_df.columns = [
    "HDI_Rank",
    "Country",
    "HDI_1990",
    "HDI_2000",
    "HDI_2010",
    "HDI_2020",
    "HDI_2022",
    "HDI_2023",
    "HDI_2024",
    "HDI_2025",
    "HDI_Rank_Change_2020_2025",
    "HDI_Growth_1990_2000",
    "HDI_Growth_2000_2010",
    "HDI_Growth_2010_2025",
    "HDI_Growth_1990_2025"
]

# 5. Convert numerical columns
numeric_columns = [
    col for col in clean_df.columns
    if col != "Country"
]

for col in numeric_columns:
    clean_df[col] = pd.to_numeric(
        clean_df[col], errors="coerce"
    )

# 6. Remove duplicate countries
clean_df = clean_df.drop_duplicates(
    subset=["Country"]
)

# 7. Sort by HDI rank
clean_df = clean_df.sort_values("HDI_Rank")

# 8. Save cleaned dataset
os.makedirs("datasets", exist_ok=True)

clean_df.to_csv(
    "datasets/undp_trends_cleaned.csv",
    index=False
)

# 9. Display results
print("\nUNDP TABLE 2 PREPROCESSING COMPLETED")
print("------------------------------------")

print("Country records:", len(clean_df))
print("Total columns:", len(clean_df.columns))

print("\nMissing values:")
print(clean_df.isnull().sum())

print("\nDataset preview:")
print(clean_df.head())

print("\nSaved: datasets/undp_trends_cleaned.csv")