
import requests
import pandas as pd
import time
import os

BASE_URL = "https://api.worldbank.org/v2"

INDICATORS = {
    "GDP_Per_Capita": "NY.GDP.PCAP.CD",
    "Poverty": "SI.POV.DDAY",
    "Unemployment": "SL.UEM.TOTL.ZS",
    "Health_Expenditure": "SH.XPD.CHEX.GD.ZS",
    "Internet_Users": "IT.NET.USER.ZS",
    "Population_Growth": "SP.POP.GROW",
    "Electricity_Access": "EG.ELC.ACCS.ZS",
    "Female_Labour": "SL.TLF.CACT.FE.ZS"
}

def fetch_indicator(name, code):
    records = []
    page = 1

    while True:
        url = f"{BASE_URL}/country/all/indicator/{code}"

        params = {
            "date": "2000:2023",
            "format": "json",
            "per_page": 20000,
            "page": page
        }

        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()

        result = response.json()

        if not isinstance(result, list) or len(result) < 2:
            break

        metadata, data = result

        for item in data or []:
            # Exclude regional and income-group aggregates
            if item.get("region", {}).get("id") == "NA":
                continue

            if item["value"] is not None:
                records.append({
                    "Country": item["country"]["value"],
                    "Country_Code": item["countryiso3code"],
                    "Year": int(item["date"]),
                    "Indicator": name,
                    "Value": item["value"]
                })

        if page >= metadata["pages"]:
            break

        page += 1
        time.sleep(0.2)

    return records

all_records = []

for name, code in INDICATORS.items():
    print(f"Downloading: {name}")

    try:
        all_records.extend(fetch_indicator(name, code))
    except Exception as error:
        print(f"Error downloading {name}: {error}")

df = pd.DataFrame(all_records)

os.makedirs("datasets", exist_ok=True)

df.to_csv(
    "datasets/world_bank_data.csv",
    index=False
)

print("\nDownload completed!")
print("Total observations:", len(df))
print("Unique countries:", df["Country_Code"].nunique())
print("Indicators:", df["Indicator"].nunique())
print(df.head())