import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


df = pd.read_csv('house_prices.csv')
df.columns = df.columns.str.strip()  

df[['square_footage', 'bedrooms', 'bathrooms', 'price']] = df[
    ['square_footage', 'bedrooms', 'bathrooms', 'price']
].apply(pd.to_numeric, errors='coerce')

df.dropna(inplace=True)

print("✅ Data loaded and cleaned successfully!")
print(df.head())


X = df[['square_footage', 'bedrooms', 'bathrooms']]
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = LinearRegression()
model.fit(X_train, y_train)


y_pred = model.predict(X_test)

print(f"\n{'='*40}")
print("🏠 HOUSE PRICE PREDICTION RESULTS")
print('='*40)
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"Intercept: ${model.intercept_:,.2f}")
print("\nCoefficients:")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature}: ${coef:,.2f}")

example_df = pd.DataFrame([[2000, 3, 2]], columns=['square_footage', 'bedrooms', 'bathrooms'])
predicted_price = model.predict(example_df)[0]

print(f"\n📊 Example Prediction:")
print(f"House: 2000 sq ft, 3 bedrooms, 2 bathrooms")
print(f"Predicted price: ${predicted_price:,.2f}")
