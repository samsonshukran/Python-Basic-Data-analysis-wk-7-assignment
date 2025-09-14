# ==============================================================
# 📌 DATA ANALYSIS & VISUALIZATION ASSIGNMENT
# Objective:
# 1. Load and explore a dataset using pandas
# 2. Perform basic analysis
# 3. Create 4 different types of visualizations using matplotlib/seaborn
# ==============================================================

# --- Import Required Libraries ---
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ==============================================================
# 🧩 TASK 1: LOAD AND EXPLORE THE DATASET
# ==============================================================

try:
    # Load Iris dataset
    iris_data = load_iris()
    df = pd.DataFrame(iris_data.data, columns=iris_data.feature_names)
    df['species'] = iris_data.target
    df['species'] = df['species'].map({i: name for i, name in enumerate(iris_data.target_names)})
    print("✅ Dataset loaded successfully!\n")
except FileNotFoundError:
    print("❌ Error: Dataset not found.")
except Exception as e:
    print(f"❌ Unexpected error: {e}")

# Display first 5 rows
print("📍 First 5 Rows of Dataset:")
print(df.head())

# Check data types and missing values
print("\n📍 Dataset Info:")
print(df.info())

print("\n📍 Checking Missing Values:")
print(df.isnull().sum())

# Clean dataset (no missing values found, so no cleaning needed)
print("\n✅ No missing values. Dataset is clean.\n")

# ==============================================================
# 🧩 TASK 2: BASIC DATA ANALYSIS
# ==============================================================

# 1. Basic statistics
print("📊 BASIC STATISTICS:")
print(df.describe())

# 2. Grouping by Species
grouped_means = df.groupby('species').mean()
print("\n📊 MEAN VALUES GROUPED BY SPECIES:")
print(grouped_means)

# 3. Findings/Observations
print("\n🔎 FINDINGS / OBSERVATIONS:")
print("- Iris-setosa generally has the smallest sepal and petal dimensions.")
print("- Iris-virginica generally has the largest petal length and width.")
print("- There is a clear pattern: setosa < versicolor < virginica in most measurements.")

# ==============================================================
# 🧩 TASK 3: DATA VISUALIZATION
# ==============================================================

# --- 1. LINE CHART (Petal Length Trend over Samples) ---
plt.figure(figsize=(10, 5))
plt.plot(df.index, df['petal length (cm)'], label='Petal Length', color='blue')
plt.title("Line Chart: Petal Length Trend")
plt.xlabel("Sample Index")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

# --- 2. BAR CHART (Average Petal Length per Species) ---
plt.figure(figsize=(8, 5))
sns.barplot(x='species', y='petal length (cm)', data=df, estimator=np.mean, palette='viridis')
plt.title("Bar Chart: Average Petal Length per Species")
plt.xlabel("Species")
plt.ylabel("Average Petal Length (cm)")
plt.show()

# --- 3. HISTOGRAM (Sepal Length Distribution) ---
plt.figure(figsize=(8, 5))
plt.hist(df['sepal length (cm)'], bins=15, edgecolor='black', color='orange')
plt.title("Histogram: Sepal Length Distribution")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Frequency")
plt.show()

# --- 4. SCATTER PLOT (Sepal Length vs Petal Length) ---
plt.figure(figsize=(8, 5))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='deep')
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend(title="Species")
plt.show()

print("\n✅ All tasks completed successfully!")
