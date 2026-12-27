import pandas as pd
import mysql.connector
from mysql.connector import Error

# -----------------------------------
# 1. CONNECT TO MYSQL
# -----------------------------------

try:
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="sanvi@2007",
        database="human_development_db"
    )

    cursor = conn.cursor()

    print("MySQL connected successfully!")

except Error as e:
    print("MySQL connection error:", e)
    raise SystemExit


# -----------------------------------
# 2. LOAD CSV DATASETS
# -----------------------------------

master = pd.read_csv(
    "datasets/human_development_master.csv"
)

trends = pd.read_csv(
    "datasets/human_development_trends.csv"
)

print("CSV datasets loaded successfully!")


# -----------------------------------
# 3. POPULATE COUNTRY DIMENSION
# -----------------------------------

countries = master[
    ["Country_Code", "Country"]
].drop_duplicates()

for _, row in countries.iterrows():

    cursor.execute(
        """
        INSERT INTO Dim_Country
        (Country_Code, Country_Name)
        VALUES (%s, %s)
        ON DUPLICATE KEY UPDATE
        Country_Name = VALUES(Country_Name)
        """,
        (
            row["Country_Code"],
            row["Country"]
        )
    )

conn.commit()

print("Country dimension loaded!")


# -----------------------------------
# 4. POPULATE YEAR DIMENSION
# -----------------------------------

years = set(trends["Year"].dropna().astype(int))

# UNDP Table 1 snapshot year
years.add(2025)

# World Bank snapshot year
years.add(2023)

for year in sorted(years):

    cursor.execute(
        """
        INSERT IGNORE INTO Dim_Year (Year)
        VALUES (%s)
        """,
        (year,)
    )

conn.commit()

print("Year dimension loaded!")


# -----------------------------------
# 5. PREPARE INDICATOR DIMENSION
# -----------------------------------

indicator_categories = {
    "HDI_Value": "Human Development",
    "Life_Expectancy": "Health",
    "Expected_Years_Schooling": "Education",
    "Mean_Years_Schooling": "Education",
    "GNI_Per_Capita": "Income",
    "Electricity_Access": "Infrastructure",
    "Female_Labour": "Employment",
    "GDP_Per_Capita": "Economy",
    "Health_Expenditure": "Health",
    "Internet_Users": "Technology",
    "Population_Growth": "Population",
    "Poverty": "Poverty",
    "Unemployment": "Employment"
}

for indicator, category in indicator_categories.items():

    cursor.execute(
        """
        INSERT IGNORE INTO Dim_Indicator
        (Indicator_Name, Indicator_Category)
        VALUES (%s, %s)
        """,
        (indicator, category)
    )

conn.commit()

print("Indicator dimension loaded!")


# -----------------------------------
# 6. GET DIMENSION IDS
# -----------------------------------

cursor.execute(
    "SELECT Country_Code, Country_ID FROM Dim_Country"
)

country_ids = dict(cursor.fetchall())

cursor.execute(
    "SELECT Year, Year_ID FROM Dim_Year"
)

year_ids = dict(cursor.fetchall())

cursor.execute(
    """
    SELECT Indicator_Name, Indicator_ID
    FROM Dim_Indicator
    """
)

indicator_ids = dict(cursor.fetchall())


# -----------------------------------
# 7. PREPARE FACT TABLE DATA
# -----------------------------------

fact_records = []

# Master dataset:
# UNDP indicators belong to 2025.
# World Bank snapshot indicators belong to 2023.

undp_indicators = [
    "HDI_Value",
    "Life_Expectancy",
    "Expected_Years_Schooling",
    "Mean_Years_Schooling",
    "GNI_Per_Capita"
]

world_bank_indicators = [
    "Electricity_Access",
    "Female_Labour",
    "GDP_Per_Capita",
    "Health_Expenditure",
    "Internet_Users",
    "Population_Growth",
    "Poverty",
    "Unemployment"
]


def add_fact(country_code, year, indicator, value):

    if pd.isna(value):
        return

    if country_code not in country_ids:
        return

    if year not in year_ids:
        return

    if indicator not in indicator_ids:
        return

    fact_records.append((
        country_ids[country_code],
        year_ids[year],
        indicator_ids[indicator],
        float(value)
    ))


# Master dataset indicators

for _, row in master.iterrows():

    country_code = row["Country_Code"]

    for indicator in undp_indicators:
        add_fact(
            country_code,
            2025,
            indicator,
            row[indicator]
        )

    for indicator in world_bank_indicators:
        add_fact(
            country_code,
            2023,
            indicator,
            row[indicator]
        )


# Historical trends dataset

trend_indicators = [
    "HDI_Value",
    "Electricity_Access",
    "Female_Labour",
    "GDP_Per_Capita",
    "Health_Expenditure",
    "Internet_Users",
    "Population_Growth",
    "Poverty",
    "Unemployment"
]

for _, row in trends.iterrows():

    country_code = row["Country_Code"]
    year = int(row["Year"])

    for indicator in trend_indicators:

        if indicator in trends.columns:

            add_fact(
                country_code,
                year,
                indicator,
                row[indicator]
            )


# Remove duplicate country-year-indicator records

fact_df = pd.DataFrame(
    fact_records,
    columns=[
        "Country_ID",
        "Year_ID",
        "Indicator_ID",
        "Indicator_Value"
    ]
)

fact_df = fact_df.drop_duplicates(
    subset=[
        "Country_ID",
        "Year_ID",
        "Indicator_ID"
    ]
)


# -----------------------------------
# 8. LOAD FACT TABLE
# -----------------------------------

insert_query = """
INSERT INTO Fact_Human_Development
(Country_ID, Year_ID, Indicator_ID, Indicator_Value)
VALUES (%s, %s, %s, %s)
"""

cursor.executemany(
    insert_query,
    fact_df.values.tolist()
)

conn.commit()

print("Fact table loaded successfully!")


# -----------------------------------
# 9. DISPLAY FINAL RESULTS
# -----------------------------------

for table in [
    "Dim_Country",
    "Dim_Year",
    "Dim_Indicator",
    "Fact_Human_Development"
]:

    cursor.execute(
        f"SELECT COUNT(*) FROM {table}"
    )

    count = cursor.fetchone()[0]

    print(f"{table}: {count} records")


# -----------------------------------
# 10. CLOSE CONNECTION
# -----------------------------------

cursor.close()
conn.close()

print("\nETL PROCESS COMPLETED SUCCESSFULLY!")