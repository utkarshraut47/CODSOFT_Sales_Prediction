import warnings
warnings.filterwarnings("ignore")

from pathlib import Path

import pandas as pd
import numpy as np

csv_path = Path(__file__).with_name('advertising.csv')
df = pd.read_csv(csv_path)

print('First 5 rows of the dataset:')
print(df.head())
print('\nDataset information:')
df.info()
print('\nDescriptive statistics:')
print(df.describe())

import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
sns.scatterplot(x='TV', y='Sales', data=df)
plt.title('TV Advertising vs. Sales')
plt.xlabel('TV Advertising Spend')
plt.ylabel('Sales')
plt.show()

plt.figure(figsize=(10, 5))
sns.scatterplot(x='Radio', y='Sales', data=df)
plt.title('Radio Advertising vs. Sales')
plt.xlabel('Radio Advertising Spend')
plt.ylabel('Sales')
plt.show()

plt.figure(figsize=(10, 5))
sns.scatterplot(x='Newspaper', y='Sales', data=df)
plt.title('Newspaper Advertising vs. Sales')
plt.xlabel('Newspaper Advertising Spend')
plt.ylabel('Sales')
plt.show()

X = df[['TV', 'Radio', 'Newspaper']]
y = df['Sales']

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error (MAE): {mae:.2f}")
print(f"Mean Squared Error (MSE): {mse:.2f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"R-squared (R2): {r2:.2f}")

plt.figure(figsize=(10, 6))
sns.scatterplot(x=y_test, y=y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linestyle='--')
plt.title('Actual vs. Predicted Sales')
plt.xlabel('Actual Sales')
plt.ylabel('Predicted Sales')
plt.grid(True)
plt.show()

results_df = pd.DataFrame({
    'Actual Sales': y_test,
    'Predicted Sales': y_pred
})

plt.figure(figsize=(10, 6))
sns.histplot(results_df['Actual Sales'], color='blue', label='Actual Sales', kde=True, stat='density', linewidth=0.5)
sns.histplot(results_df['Predicted Sales'], color='lightblue', label='Predicted Sales', kde=True, stat='density', linewidth=0.5, alpha=0.7)
plt.title('Distribution of Actual vs. Predicted Sales')
plt.xlabel('Sales (in thousands)')
plt.ylabel('Density')
plt.legend()
plt.grid(True)
plt.show()

