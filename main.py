import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# Load data
df = pd.read_csv("customer_data.csv")

# Features and target
X = df[['TotalPurchases', 'AveragePurchaseValue', 'VisitFrequency', 'TimeSinceLastPurchase']]
y = df['CLV']

# Split into train/test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Show performance
print("R² Score:", r2_score(y_test, y_pred))
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("Test Predictions:", y_pred)

# Take user input
try:
    total = int(input("Total purchases: ").strip())
    avg = float(input("Average purchase value: ").strip())
    freq = int(input("Visit frequency: ").strip())
    days = int(input("Time since last purchase (days): ").strip())

    # Create input DataFrame to avoid sklearn warning
    new_customer_df = pd.DataFrame([[total, avg, freq, days]], columns=[
        'TotalPurchases', 'AveragePurchaseValue', 'VisitFrequency', 'TimeSinceLastPurchase'])

    predicted_clv = model.predict(new_customer_df)

    print("\nNew Customer Input:", [total, avg, freq, days])
    print("Predicted Customer Lifetime Value (CLV): ₹", round(predicted_clv[0], 2))

except ValueError:
    print("Invalid input. Please enter numbers only.")
