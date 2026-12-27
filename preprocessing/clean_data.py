import pandas as pd
import requests
import os

# 1. Load dataset
df = pd.read_csv("datasets/world_bank_data.csv")

print("Original dataset shape:", df.shape)

# 2. Download World Bank country metadata
url = "https://api.worldbank.org/v2/country"
params = {
    "format": "json",
    "per_page": 400
}

response = requests.get(url, params=params, timeout=60)
response.raise_for_status()

result = response.json()
countries = result[1]

# 3. Identify actual countries/economies
valid_countries = {
    item["name"]
    for item in countries
    if item["region"]["id"] != "NA"
}

# 4. Remove regional and income-group aggregates
df = df[df["Country"].isin(valid_countries)].copy()

# 5. Remove records without country codes
df = df.dropna(subset=["Country_Code"])

# 6. Remove duplicate observations
df = df.drop_duplicates(
    subset=["Country_Code", "Year", "Indicator"]
)

# 7. Correct data types
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
df["Value"] = pd.to_numeric(df["Value"], errors="coerce")

# 8. Remove invalid records
df = df.dropna(
    subset=["Country_Code", "Year", "Indicator", "Value"]
)

df["Year"] = df["Year"].astype(int)

# 9. Sort dataset
df = df.sort_values(
    by=["Country", "Year", "Indicator"]
)

# 10. Save cleaned dataset
os.makedirs("datasets", exist_ok=True)

df.to_csv(
    "datasets/world_bank_cleaned.csv",
    index=False
)

# 11. Display results
print("\nPREPROCESSING COMPLETED")
print("-----------------------")
print("Cleaned records:", len(df))
print("Unique countries/economies:", df["Country_Code"].nunique())
print("Indicators:", df["Indicator"].nunique())
print("Year range:", df["Year"].min(), "-", df["Year"].max())

print("\nRecords per indicator:")
print(df["Indicator"].value_counts())

print("\nMissing values:")
print(df.isnull().sum())

print("\nCleaned dataset preview:")
print(df.head())