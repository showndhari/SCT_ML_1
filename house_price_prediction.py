import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Step 1: Load and clean dataset
df = pd.read_csv('house_prices.csv')
df.columns = df.columns.str.strip()  # Remove extra spaces from column names

# Step 2: Convert relevant columns to numeric and drop invalid rows
df[['square_footage', 'bedrooms', 'bathrooms', 'price']] = df[
    ['square_footage', 'bedrooms', 'bathrooms', 'price']
].apply(pd.to_numeric, errors='coerce')

df.dropna(inplace=True)

print("✅ Data loaded and cleaned successfully!")
print(df.head())

# Step 3: Prepare features and target
X = df[['square_footage', 'bedrooms', 'bathrooms']]
y = df['price']

# Step 4: Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 6: Predict and evaluate
y_pred = model.predict(X_test)

print(f"\n{'='*40}")
print("🏠 HOUSE PRICE PREDICTION RESULTS")
print('='*40)
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"Intercept: ${model.intercept_:,.2f}")
print("\nCoefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature}: ${coef:,.2f}")

# Step 7: Example prediction
example_df = pd.DataFrame([[2000, 3, 2]], columns=['square_footage', 'bedrooms', 'bathrooms'])
predicted_price = model.predict(example_df)[0]

print(f"\n📊 Example Prediction:")
print(f"House: 2000 sq ft, 3 bedrooms, 2 bathrooms")
print(f"Predicted price: ${predicted_price:,.2f}")
