# 🌍 Human Development Pattern Analysis Using Data Mining and Data Warehousing

## 📌 Project Overview

Human Development Pattern Analysis is a data mining and data warehousing project that analyses human development patterns across different countries using indicators such as education, income, health, electricity access, internet usage and employment.

The project integrates datasets from the United Nations Development Programme (UNDP) and World Bank to discover meaningful patterns, relationships and trends in human development.

It uses data mining techniques and OLAP operations to analyse development indicators and presents the findings through an interactive Streamlit dashboard.

## 🎯 Objectives

- Analyse human development patterns across countries.
- Identify relationships between education, income, health and other socioeconomic indicators.
- Group countries based on similar development characteristics.
- Discover interesting associations among development indicators.
- Classify countries into different Human Development Index (HDI) categories.
- Build a data warehouse for multidimensional analysis.
- Visualize analytical results through an interactive dashboard.

## 📊 Datasets Used

### 1. UNDP Human Development Dataset
Source: United Nations Development Programme (UNDP).

Contains:
- Human Development Index (HDI)
- HDI Rank
- Life Expectancy
- Expected Years of Schooling
- Mean Years of Schooling
- Gross National Income (GNI) per Capita
- Historical HDI Trends

### 2. World Bank Dataset
Source: World Bank Open Data.

Contains:
- GDP per Capita
- Poverty
- Unemployment
- Health Expenditure
- Internet Users
- Population Growth
- Electricity Access
- Female Labour Force Participation

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data processing |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning |
| MLxtend | Apriori algorithm |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| Streamlit | Interactive dashboard |
| MySQL | Data warehouse |
| MySQL Workbench | Database management |
| VS Code | Development environment |

## ⚙️ Project Methodology

The project follows these major phases:

1. **Data Collection:** Collecting datasets from UNDP and World Bank.
2. **Data Preprocessing:** Cleaning missing values, removing duplicates and preparing datasets.
3. **Data Integration:** Combining datasets using country codes and relevant years.
4. **Data Warehousing:** Designing a star schema and loading data using ETL.
5. **Exploratory Data Analysis:** Analysing HDI distributions, trends and relationships.
6. **Data Mining:** Applying K-Means, Apriori and Decision Tree techniques.
7. **OLAP Analysis:** Performing multidimensional analysis using MySQL.
8. **Dashboard Development:** Creating an interactive Streamlit dashboard.

## 🧠 Data Mining Techniques

### 1. K-Means Clustering

Groups countries into three clusters based on similarities in human development and socioeconomic indicators.

### 2. Apriori Association Rule Mining

Identifies interesting relationships and frequent patterns among development indicators.

### 3. Decision Tree Classification

Classifies countries into four HDI categories:

- Low
- Medium
- High
- Very High

**Model Accuracy:** 74.36% on the test dataset.

## 🏢 Data Warehouse Design

The project uses a Star Schema consisting of four tables:

- `Dim_Country`
- `Dim_Year`
- `Dim_Indicator`
- `Fact_Human_Development`

ETL (Extract, Transform, Load) is performed using Python and MySQL Connector.

## 📈 OLAP Operations

The following OLAP operations are implemented:

| Operation | Description |
|---|---|
| Roll-up | Summarizes indicator values by year |
| Drill-down | Displays detailed country-level information |
| Slice | Filters data by a particular year and indicator |
| Dice | Filters selected countries, years and indicators |
| Pivot | Compares HDI values across countries and years |

## 📊 Interactive Dashboard

The Streamlit dashboard provides six sections:

1. **Overview:** Displays overall HDI statistics and top-performing countries.
2. **Country Analysis:** Shows country-specific development indicators.
3. **HDI Trends:** Visualizes historical HDI changes over time.
4. **K-Means Clustering:** Displays country clusters and their distribution.
5. **Apriori Association Rules:** Displays discovered association rules.
6. **Decision Tree Results:** Presents classification results and feature importance.

## 📁 Project Structure

```text
Human_Development_Analysis/
│
├── analysis/
│   ├── eda.py
│   └── outputs/
│
├── data_collection/
│   └── world_bank_api.py
│
├── datasets/
│   ├── human_development_master.csv
│   ├── human_development_trends.csv
│   ├── undp_hdi_cleaned.csv
│   ├── undp_trends_cleaned.csv
│   └── world_bank_cleaned.csv
│
├── dashboard/
│   └── app.py
│
├── mining/
│   ├── kmeans_clustering.py
│   ├── apriori_mining.py
│   ├── decision_tree.py
│   └── outputs/
│
├── preprocessing/
│   ├── clean_data.py
│   ├── clean_undp_table1.py
│   ├── clean_undp_table2.py
│   └── integrate_data.py
│
├── warehouse/
│   └── etl.py
│
├── requirements.txt
├── .gitignore
└── main.py
```

## ▶️ How to Run the Project Locally

### Step 1: Clone the repository

```bash
git clone https://github.com/SanviPraveen/Human-Development-Analysis-Datamining.git
```

### Step 2: Navigate to the project folder

```bash
cd Human-Development-Analysis-Datamining
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open in your web browser.

## 📌 Key Results

- Analysed 193 countries using integrated human development data.
- Created a MySQL star-schema data warehouse.
- Implemented three data mining techniques.
- Identified three country clusters using K-Means.
- Generated 757 association rules using Apriori.
- Achieved 74.36% accuracy using Decision Tree classification.
- Implemented five OLAP operations.
- Developed an interactive dashboard using Streamlit.

## ⚠️ Limitations

- Some socioeconomic indicators contain missing values due to differences in data availability.
- Median imputation is used for selected missing values during data mining.
- Association rules indicate relationships, not causation.
- Clustering results show moderate separation between groups.
- Decision Tree accuracy is based on a relatively small test set of 39 countries.
- Some indicators in the integrated master dataset represent different reference years.

## 🔮 Future Enhancements

- Include additional socioeconomic indicators.
- Compare multiple machine learning classification models.
- Improve clustering performance.
- Add predictive analysis for future HDI trends.
- Expand the dashboard with additional interactive visualizations.

## 👩‍💻 Project Information

**Project Title:** Human Development Pattern Analysis Using Data Mining and Data Warehousing

**Project Type:** Academic Project

**Domain:** Data Mining and Data Warehousing

**Programming Language:** Python

**Database:** MySQL

**Dashboard:** Streamlit

## 📚 Data Sources

- UNDP Human Development Reports: https://hdr.undp.org/data-center
- World Bank Open Data: https://data.worldbank.org/

---

*Developed as an academic project to explore human development patterns through data mining and data warehousing.*
