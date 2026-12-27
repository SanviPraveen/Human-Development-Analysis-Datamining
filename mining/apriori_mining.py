import pandas as pd
import matplotlib.pyplot as plt
import os

from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.impute import SimpleImputer

# -----------------------------------------
# 1. LOAD DATASET
# -----------------------------------------

data = pd.read_csv(
    "datasets/human_development_master.csv"
)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# -----------------------------------------
# 2. SELECT INDICATORS
# -----------------------------------------

features = [
    "HDI_Value",
    "GDP_Per_Capita",
    "Internet_Users",
    "Electricity_Access",
    "Health_Expenditure",
    "Unemployment",
    "Female_Labour"
]

X = data[features].copy()

X = X.apply(pd.to_numeric, errors="coerce")

print("\nMissing values:")
print(X.isnull().sum())


# -----------------------------------------
# 3. HANDLE MISSING VALUES
# -----------------------------------------

imputer = SimpleImputer(strategy="median")

X_imputed = pd.DataFrame(
    imputer.fit_transform(X),
    columns=features
)

print("\nMissing values handled using median imputation.")


# -----------------------------------------
# 4. DISCRETIZATION
# -----------------------------------------

# Convert numerical values into categories:
# Low, Medium and High.

transactions = pd.DataFrame(index=X_imputed.index)

for column in features:

    categories = pd.qcut(
        X_imputed[column].rank(method="first"),
        q=3,
        labels=["Low", "Medium", "High"]
    )

    transactions[column] = (
        column + "_" + categories.astype(str)
    )

print("\nDiscretization completed!")

print("\nSample transactions:")
print(transactions.head())


# -----------------------------------------
# 5. ONE-HOT ENCODING
# -----------------------------------------

basket = pd.get_dummies(transactions)

basket = basket.astype(bool)

print("\nOne-hot encoding completed!")
print("Transaction shape:", basket.shape)


# -----------------------------------------
# 6. GENERATE FREQUENT ITEMSETS
# -----------------------------------------

frequent_itemsets = apriori(
    basket,
    min_support=0.08,
    use_colnames=True
)

frequent_itemsets = frequent_itemsets.sort_values(
    by="support",
    ascending=False
)

print("\nFREQUENT ITEMSETS")
print(frequent_itemsets.head(15))


# -----------------------------------------
# 7. GENERATE ASSOCIATION RULES
# -----------------------------------------

if len(frequent_itemsets) >= 2:

    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=0.60
    )

    if not rules.empty:

        rules = rules.sort_values(
            by="lift",
            ascending=False
        )

        print("\nTOP ASSOCIATION RULES")

        print(
            rules[
                [
                    "antecedents",
                    "consequents",
                    "support",
                    "confidence",
                    "lift"
                ]
            ].head(15).to_string(index=False)
        )

    else:
        print("\nNo association rules found.")
        rules = pd.DataFrame()

else:

    print("\nNot enough frequent itemsets to generate rules.")
    rules = pd.DataFrame()


# -----------------------------------------
# 8. CREATE OUTPUT FOLDER
# -----------------------------------------

os.makedirs("mining/outputs", exist_ok=True)


# -----------------------------------------
# 9. SAVE FREQUENT ITEMSETS
# -----------------------------------------

frequent_itemsets["itemsets"] = (
    frequent_itemsets["itemsets"].apply(
        lambda items: ", ".join(sorted(items))
    )
)

frequent_itemsets.to_csv(
    "mining/outputs/frequent_itemsets.csv",
    index=False
)


# -----------------------------------------
# 10. SAVE ASSOCIATION RULES
# -----------------------------------------

if not rules.empty:

    rules_to_save = rules.copy()

    rules_to_save["antecedents"] = (
        rules_to_save["antecedents"].apply(
            lambda items: ", ".join(sorted(items))
        )
    )

    rules_to_save["consequents"] = (
        rules_to_save["consequents"].apply(
            lambda items: ", ".join(sorted(items))
        )
    )

    rules_to_save.to_csv(
        "mining/outputs/association_rules.csv",
        index=False
    )


# -----------------------------------------
# 11. VISUALIZE TOP RULES
# -----------------------------------------

if not rules.empty:

    top_rules = rules.head(10).copy()

    top_rules["Rule"] = top_rules.apply(
        lambda row:
        ", ".join(sorted(row["antecedents"]))
        + " -> "
        + ", ".join(sorted(row["consequents"])),
        axis=1
    )

    plt.figure(figsize=(12, 7))

    plt.barh(
        top_rules["Rule"],
        top_rules["lift"]
    )

    plt.xlabel("Lift")
    plt.ylabel("Association Rules")
    plt.title("Top 10 Association Rules by Lift")

    plt.gca().invert_yaxis()

    plt.tight_layout()

    plt.savefig(
        "mining/outputs/apriori_rules.png"
    )

    plt.close()


# -----------------------------------------
# 12. FINAL RESULTS
# -----------------------------------------

print("\n--------------------------------")
print("APRIORI MINING COMPLETED!")
print("--------------------------------")

print(
    "Frequent itemsets:",
    len(frequent_itemsets)
)

print(
    "Association rules:",
    len(rules)
)

print("\nGenerated files:")
print("1. frequent_itemsets.csv")

if not rules.empty:
    print("2. association_rules.csv")
    print("3. apriori_rules.png")