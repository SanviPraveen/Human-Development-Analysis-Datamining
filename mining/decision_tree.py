import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# -----------------------------------------
# 1. LOAD DATASET
# -----------------------------------------

data = pd.read_csv(
    "datasets/human_development_master.csv"
)

print("Dataset loaded successfully!")
print("Dataset shape:", data.shape)


# -----------------------------------------
# 2. CREATE HDI CATEGORIES
# -----------------------------------------

def classify_hdi(hdi):

    if hdi < 0.550:
        return "Low"
    elif hdi < 0.700:
        return "Medium"
    elif hdi < 0.800:
        return "High"
    else:
        return "Very High"


data["HDI_Category"] = data["HDI_Value"].apply(
    classify_hdi
)

print("\nHDI CATEGORY DISTRIBUTION")
print(data["HDI_Category"].value_counts())


# -----------------------------------------
# 3. SELECT PREDICTOR FEATURES
# -----------------------------------------

features = [
    "GDP_Per_Capita",
    "Internet_Users",
    "Electricity_Access",
    "Health_Expenditure",
    "Unemployment",
    "Female_Labour",
    "Population_Growth"
]

X = data[features].apply(
    pd.to_numeric,
    errors="coerce"
)

y = data["HDI_Category"]

# -----------------------------------------
# 4. SPLIT TRAINING AND TEST DATA
# -----------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# -----------------------------------------
# 5. HANDLE MISSING VALUES
# -----------------------------------------

imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=features,
    index=X_train.index
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=features,
    index=X_test.index
)

print("\nMissing values handled successfully!")


# -----------------------------------------
# 6. TRAIN DECISION TREE MODEL
# -----------------------------------------

model = DecisionTreeClassifier(
    criterion="entropy",
    max_depth=4,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

print("\nDecision Tree model trained successfully!")


# -----------------------------------------
# 7. MAKE PREDICTIONS
# -----------------------------------------

y_pred = model.predict(X_test)


# -----------------------------------------
# 8. EVALUATE MODEL
# -----------------------------------------

accuracy = accuracy_score(
    y_test,
    y_pred
)

print("\nMODEL ACCURACY:", round(accuracy * 100, 2), "%")

print("\nCLASSIFICATION REPORT")

print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# -----------------------------------------
# 9. CONFUSION MATRIX
# -----------------------------------------

os.makedirs("mining/outputs", exist_ok=True)

labels = ["Low", "Medium", "High", "Very High"]

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=labels
)

display.plot(
    cmap="Blues",
    xticks_rotation=45
)

plt.title("Decision Tree Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "mining/outputs/decision_tree_confusion_matrix.png"
)

plt.close()


# -----------------------------------------
# 10. VISUALIZE DECISION TREE
# -----------------------------------------

plt.figure(figsize=(20, 10))

plot_tree(
    model,
    feature_names=features,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    fontsize=8
)

plt.title("Human Development Classification - Decision Tree")

plt.savefig(
    "mining/outputs/decision_tree_visualization.png",
    bbox_inches="tight"
)

plt.close()


# -----------------------------------------
# 11. FEATURE IMPORTANCE
# -----------------------------------------

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
})

importance = importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance)


plt.figure(figsize=(10, 6))

plt.barh(
    importance["Feature"],
    importance["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Feature")

plt.title("Decision Tree Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "mining/outputs/decision_tree_feature_importance.png"
)

plt.close()


# -----------------------------------------
# 12. SAVE PREDICTIONS
# -----------------------------------------

results = pd.DataFrame({
    "Actual_Category": y_test,
    "Predicted_Category": y_pred
})

results.to_csv(
    "mining/outputs/decision_tree_predictions.csv"
    ,
    index=True
)

importance.to_csv(
    "mining/outputs/decision_tree_feature_importance.csv",
    index=False
)


# -----------------------------------------
# 13. FINAL RESULTS
# -----------------------------------------

print("\nGENERATED FILES:")
print("1. decision_tree_confusion_matrix.png")
print("2. decision_tree_visualization.png")
print("3. decision_tree_feature_importance.png")
print("4. decision_tree_predictions.csv")
print("5. decision_tree_feature_importance.csv")

print("\nDECISION TREE CLASSIFICATION COMPLETED!")