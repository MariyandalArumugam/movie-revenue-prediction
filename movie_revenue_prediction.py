# Movie Revenue Prediction Project

# Importing libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

# --------------------------
# Step 1: Create the Dataset
# --------------------------
data = {
    'Budget': [50, 100, 30, 70, 200, 150, 120, 90, 80, 60],
    'Cast_Popularity': [80, 95, 60, 70, 99, 85, 90, 75, 65, 60],
    'Genre': ['Action', 'Comedy', 'Action', 'Drama', 'Action', 'Comedy', 'Drama', 'Comedy', 'Drama', 'Action'],
    'Revenue': [150, 300, 90, 200, 500, 350, 250, 180, 160, 120]
}

df = pd.DataFrame(data)

# --------------------------
# Step 2: Explore the Data
# --------------------------
print("----- Dataset -----")
print(df)

# Plot Budget vs Revenue
plt.figure(figsize=(8,5))
sns.scatterplot(x='Budget', y='Revenue', data=df, hue='Genre', s=100)
plt.title('Budget vs Revenue by Genre')
plt.xlabel('Budget (in million $)')
plt.ylabel('Revenue (in million $)')
plt.show()

# Correlation Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation')
plt.show()

# --------------------------
# Step 3: Preprocessing
# --------------------------
# Encode Genre column
le = LabelEncoder()
df['Genre'] = le.fit_transform(df['Genre'])

# Features and Target
X = df[['Budget', 'Cast_Popularity', 'Genre']]
y = df['Revenue']

# --------------------------
# Step 4: Train-Test Split
# --------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --------------------------
# Step 5: Train the Model
# --------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# --------------------------
# Step 6: Predict and Evaluate
# --------------------------
y_pred = model.predict(X_test)

print("\n----- Predictions vs Actual -----")
comparison = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred})
print(comparison)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"\nMean Squared Error: {mse:.2f}")
print(f"R² Score: {r2:.2f}")

# --------------------------
# Step 7: Predict Revenue for a New Movie
# --------------------------
print("\n----- Predict Revenue for New Movie -----")
new_movie = pd.DataFrame({
    'Budget': [110],
    'Cast_Popularity': [88],
    'Genre': le.transform(['Action'])  # encode genre
})
predicted_revenue = model.predict(new_movie)
print(f"Predicted Revenue: {predicted_revenue[0]:.2f} million $")