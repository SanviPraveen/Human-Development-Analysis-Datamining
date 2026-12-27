import pandas as pd
import os

# 1. Load UNDP Excel file
file_path = "datasets/HDR26_Statistical_Annex_HDI_Table .xlsx"

df = pd.read_excel(file_path, header=None)

print("Original shape:", df.shape)

# 2. Select country data rows
# Column 0 contains HDI rank for individual countries
df = df[pd.to_numeric(df[0], errors="coerce").notna()].copy()

# 3. Select useful columns
clean_df = df[[0, 1, 2, 4, 6, 8, 10, 12, 14]].copy()

# 4. Rename columns
clean_df.columns = [
    "HDI_Rank",
    "Country",
    "HDI_Value",
    "Life_Expectancy",
    "Expected_Years_Schooling",
    "Mean_Years_Schooling",
    "GNI_Per_Capita",
    "GNI_Rank_Minus_HDI_Rank",
    "HDI_Rank_2024"
]

# 5. Convert numeric columns
numeric_columns = [
    "HDI_Rank",
    "HDI_Value",
    "Life_Expectancy",
    "Expected_Years_Schooling",
    "Mean_Years_Schooling",
    "GNI_Per_Capita",
    "GNI_Rank_Minus_HDI_Rank",
    "HDI_Rank_2024"
]

for col in numeric_columns:
    clean_df[col] = pd.to_numeric(
        clean_df[col], errors="coerce"
    )

# 6. Remove duplicate countries
clean_df = clean_df.drop_duplicates(subset=["Country"])

# 7. Handle missing values
# Keep missing indicator values as NaN for now.
# We will decide how to handle them during integration.

# 8. Sort by HDI rank
clean_df = clean_df.sort_values("HDI_Rank")

# 9. Save cleaned dataset
os.makedirs("datasets", exist_ok=True)

clean_df.to_csv(
    "datasets/undp_hdi_cleaned.csv",
    index=False
)

# 10. Display results
print("\nUNDP TABLE 1 PREPROCESSING COMPLETED")
print("------------------------------------")

print("Total country records:", len(clean_df))
print("Total columns:", len(clean_df.columns))

print("\nMissing values:")
print(clean_df.isnull().sum())

print("\nDataset preview:")
print(clean_df.head())

print("\nSaved: datasets/undp_hdi_cleaned.csv")