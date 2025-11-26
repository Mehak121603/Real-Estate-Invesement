import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("india_housing_prices.csv")

print("\nBasic Info:")
print(df.info())

# -----------------------------
# Handle Missing Values
# -----------------------------
df.fillna({
    "Nearby_Schools": df["Nearby_Schools"].median(),
    "Nearby_Hospitals": df["Nearby_Hospitals"].median(),
    "Parking_Space": df["Parking_Space"].median(),
}, inplace=True)

df.drop_duplicates(inplace=True)

# -----------------------------
# Feature Engineering
# -----------------------------
df["Age_of_Property"] = 2025 - df["Year_Built"]
df["Price_per_SqFt"] = df["Price_in_Lakhs"] * 100000 / df["Size_in_SqFt"]

median_price_city = df.groupby("City")["Price_in_Lakhs"].median()
df["Good_Investment"] = df.apply(lambda x: 1 if x["Price_in_Lakhs"] <= median_price_city[x["City"]] else 0, axis=1)

print("\nNew Columns Added:")
print(df[["Age_of_Property", "Price_per_SqFt", "Good_Investment"]].head())

# -----------------------------
# Save Preprocessed File
# -----------------------------
df.to_csv("processed_housing_data.csv", index=False)
print("\nSaved: processed_housing_data.csv")

# -----------------------------
# Simple EDA Plots
# -----------------------------
plt.figure(figsize=(7,4))
sns.histplot(df["Price_in_Lakhs"], kde=True)
plt.title("Price Distribution")
plt.show()

plt.figure(figsize=(7,4))
sns.boxplot(x=df["BHK"], y=df["Price_in_Lakhs"])
plt.title("Price vs BHK")
plt.show()

correlation = df.corr(numeric_only=True)
plt.figure(figsize=(10,6))
sns.heatmap(correlation, annot=True, cmap='coolwarm')
plt.title("Correlation Heatmap")
plt.show()
