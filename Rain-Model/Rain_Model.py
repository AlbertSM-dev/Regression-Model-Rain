import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# 1. Create or load historical monthly rainfall data
# (Here we simulate 10 years of data with a seasonal sine wave + noise)
np.random.seed(42)
dates = pd.date_range(start="2015-01-01", end="2025-12-31", freq="ME")
months = dates.month
years = dates.year

# Simulate seasonal rain peaks in spring/summer
base_rain = 60 + 50 * np.sin(2 * np.pi * months / 12) + np.random.normal(0, 15, len(dates))
base_rain = np.clip(base_rain, 0, None) # Rainfall cannot be negative

df = pd.DataFrame({'Date': dates, 'Year': years, 'Month': months, 'Rainfall': base_rain})

# 2. Define Features (X) and Target (y)
X = df[['Month', 'Year']]
y = df['Rainfall']

# 3. Split into training and testing sets (keeping chronological order)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

# 4. Train a Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 5. Evaluate the model
predictions = model.predict(X_test)
mae = mean_absolute_error(y_test, predictions)
print(f"Model Mean Absolute Error: {mae:.2f} mm")

# 6. Predict rainfall for the upcoming year (e.g., 2026)
future_data = pd.DataFrame({
    'Month': list(range(1, 13)),
    'Year': [2026] * 12
})
future_predictions = model.predict(future_data)

# Display monthly predictions
print("\nPredicted Rainfall for 2026:")
months_name = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
for m_name, pred in zip(months_name, future_predictions):
    print(f"{m_name}: {pred:.1f} mm")
