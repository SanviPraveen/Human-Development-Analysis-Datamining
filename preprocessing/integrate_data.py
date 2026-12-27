import pandas as pd
import requests
import re
import os
import unicodedata

# ----------------------------------
# 1. LOAD CLEANED DATASETS
# ----------------------------------

wb = pd.read_csv("datasets/world_bank_cleaned.csv")
hdi = pd.read_csv("datasets/undp_hdi_cleaned.csv")
trends = pd.read_csv("datasets/undp_trends_cleaned.csv")

print("Datasets loaded successfully!")

# ----------------------------------
# 2. CREATE COUNTRY CODE MAPPING
# ----------------------------------

url = "https://api.worldbank.org/v2/country"

response = requests.get(
    url,
    params={"format": "json", "per_page": 400},
    timeout=60
)

response.raise_for_status()
country_data = response.json()[1]


# Normalize country names
def normalize(name):
    name = str(name).lower().strip()
    name = unicodedata.normalize("NFKD", name)

    name = "".join(
        char for char in name
        if not unicodedata.combining(char)
    )

    return re.sub(r"[^a-z0-9]", "", name)


# Create country mapping
country_mapping = {}

for item in country_data:
    if item["region"]["id"] != "NA":
        country_mapping[normalize(item["name"])] = item["id"]


# Country name corrections
aliases = {
    "slovakia": "SVK",
    "turkiye": "TUR",
    "bahamas": "BHS",
    "saintkittsandnevis": "KNA",
    "saintvincentandthegrenadines": "VCT",
    "saintlucia": "LCA",
    "kyrgyzstan": "KGZ",
    "egypt": "EGY",
    "venezuelabolivarianrepublicof": "VEN",
    "palestinestateof": "PSE",
    "eswatinikingdomof": "SWZ",
    "cotedivoire": "CIV",
    "tanzaniaunitedrepublicof": "TZA",
    "gambia": "GMB",
    "congodemocraticrepublicofthe": "COD",
    "congo": "COG",
    "yemen": "YEM",
    "somalia": "SOM",

    "hongkongchinasar": "HKG",
    "korearepublicof": "KOR",
    "koreademocraticpeoplesrepublicof": "PRK",
    "iranislamicrepublicof": "IRN",
    "moldovarepublicof": "MDA",
    "boliviaplurinationalstateof": "BOL",
    "bruneidarussalam": "BRN",
    "laopeoplesdemocraticrepublic": "LAO",
    "syrianarabrepublic": "SYR",
    "vietnamsocialistrepublic": "VNM",
    "russianfederation": "RUS",
    "czechia": "CZE",
    "turkey": "TUR",
    "micronesiafederatedstatesof": "FSM",
    "capeverde": "CPV",
    "northmacedonia": "MKD",
    "democraticrepublicofthecongo": "COD"
}

country_mapping.update(aliases)


# Add country codes to UNDP datasets
hdi["Country_Code"] = hdi["Country"].apply(
    lambda x: country_mapping.get(normalize(x))
)

trends["Country_Code"] = trends["Country"].apply(
    lambda x: country_mapping.get(normalize(x))
)


# ----------------------------------
# 3. CHECK COUNTRY CODE MAPPING
# ----------------------------------

print("\nUNDP TABLE 1 unmapped countries:")
print(hdi[hdi["Country_Code"].isna()]["Country"].tolist())

print("\nUNDP TABLE 2 unmapped countries:")
print(trends[trends["Country_Code"].isna()]["Country"].tolist())

if hdi["Country_Code"].isna().any():
    raise ValueError("Some Table 1 countries could not be mapped.")

if trends["Country_Code"].isna().any():
    raise ValueError("Some Table 2 countries could not be mapped.")


# ----------------------------------
# 4. PREPARE WORLD BANK DATA
# ----------------------------------

wb_wide = wb.pivot_table(
    index=["Country_Code", "Country", "Year"],
    columns="Indicator",
    values="Value",
    aggfunc="first"
).reset_index()

wb_wide.columns.name = None


# ----------------------------------
# 5. CREATE COUNTRY-LEVEL MASTER
# ----------------------------------

wb_2023 = wb_wide[wb_wide["Year"] == 2023].copy()

wb_2023 = wb_2023.drop(columns=["Country"])

master = pd.merge(
    hdi,
    wb_2023.drop(columns=["Year"]),
    on="Country_Code",
    how="left",
    validate="one_to_one"
)

master.to_csv(
    "datasets/human_development_master.csv",
    index=False
)


# ----------------------------------
# 6. PREPARE UNDP TRENDS
# ----------------------------------

year_columns = {
    1990: "HDI_1990",
    2000: "HDI_2000",
    2010: "HDI_2010",
    2020: "HDI_2020",
    2022: "HDI_2022",
    2023: "HDI_2023",
    2024: "HDI_2024",
    2025: "HDI_2025"
}

trend_long = trends[
    ["Country", "Country_Code"] + list(year_columns.values())
].melt(
    id_vars=["Country", "Country_Code"],
    var_name="HDI_Year",
    value_name="HDI_Value"
)

trend_long["Year"] = trend_long["HDI_Year"].map(
    {v: k for k, v in year_columns.items()}
)

trend_long = trend_long.drop(columns=["HDI_Year"])


# ----------------------------------
# 7. MERGE HISTORICAL WORLD BANK DATA
# ----------------------------------

historical = pd.merge(
    trend_long,
    wb_wide,
    on=["Country_Code", "Year"],
    how="left",
    suffixes=("_UNDP", "_WB")
)

historical.to_csv(
    "datasets/human_development_trends.csv",
    index=False
)


# ----------------------------------
# 8. DISPLAY RESULTS
# ----------------------------------

print("\nDATA INTEGRATION COMPLETED")
print("--------------------------")

print("\nCountry-level master dataset:")
print("Records:", len(master))
print("Columns:", len(master.columns))

print("\nHistorical trends dataset:")
print("Records:", len(historical))
print("Columns:", len(historical.columns))

print("\nMissing values in country master:")
print(master.isnull().sum())

print("\nMissing values in historical dataset:")
print(historical.isnull().sum())

print("\nSaved files:")
print("datasets/human_development_master.csv")
print("datasets/human_development_trends.csv")
