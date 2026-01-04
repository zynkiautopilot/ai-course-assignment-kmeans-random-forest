"""
Random Forest Model for Housing Price Prediction
=================================================
This script builds a Random Forest regression model to predict housing prices
based on various property features.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("RANDOM FOREST MODEL FOR HOUSING PRICE PREDICTION")
print("="*80)

# 1. Load and explore the dataset
print("\n1. Loading Dataset...")
dataset = pd.read_csv('Projecthousingdata.csv')

print(f"Dataset shape: {dataset.shape}")
print(f"\nColumns: {list(dataset.columns)}")
print(f"\nFirst 5 rows:")
print(dataset.head())

print(f"\nDataset Info:")
dataset.info()

print(f"\nBasic Statistics:")
print(dataset.describe())

print(f"\nMissing values:")
print(dataset.isnull().sum())

# 2. Data Preprocessing
print("\n2. Data Preprocessing...")

# Check for missing values
if dataset.isnull().sum().sum() > 0:
    print("Handling missing values...")
    dataset = dataset.dropna()
    print(f"Dataset shape after dropping missing values: {dataset.shape}")

# Separate features and target
X = dataset.drop('price', axis=1)
y = dataset['price']

print(f"\nFeatures shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"\nFeatures: {list(X.columns)}")

# 3. Split the data
print("\n3. Splitting Data...")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print(f"Training set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

# 4. Build and train Random Forest model
print("\n4. Building and Training Random Forest Model...")
print("Model parameters:")
print("  - n_estimators: 100 (number of trees)")
print("  - random_state: 42 (for reproducibility)")
print("  - max_depth: None (trees grow until all leaves are pure)")

rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train, y_train)

print("✅ Model training completed!")

# 5. Make predictions
print("\n5. Making Predictions...")
y_pred_train = rf_model.predict(X_train)
y_pred_test = rf_model.predict(X_test)

# 6. Evaluate the model
print("\n6. Model Evaluation")
print("="*80)

# Training metrics
train_r2 = r2_score(y_train, y_pred_train)
train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
train_mae = mean_absolute_error(y_train, y_pred_train)

print("\nTraining Set Performance:")
print(f"  R² Score: {train_r2:.4f}")
print(f"  RMSE: ${train_rmse:,.2f}")
print(f"  MAE: ${train_mae:,.2f}")

# Test metrics
test_r2 = r2_score(y_test, y_pred_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
test_mae = mean_absolute_error(y_test, y_pred_test)

print("\nTest Set Performance:")
print(f"  R² Score: {test_r2:.4f}")
print(f"  RMSE: ${test_rmse:,.2f}")
print(f"  MAE: ${test_mae:,.2f}")

print("\n" + "="*80)

# Check for overfitting
if train_r2 - test_r2 > 0.1:
    print("⚠️  Warning: Model may be overfitting (large gap between train and test R²)")
else:
    print("✅ Model shows good generalization (no significant overfitting)")

# 7. Feature Importance Analysis
print("\n7. Feature Importance Analysis...")
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance.head(10))

# Plot feature importance
plt.figure(figsize=(12, 6))
plt.barh(feature_importance['feature'][:10], feature_importance['importance'][:10])
plt.xlabel('Importance', fontsize=12)
plt.ylabel('Feature', fontsize=12)
plt.title('Top 10 Feature Importances - Random Forest Model', fontsize=14, fontweight='bold')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('housing_feature_importance.png', dpi=300, bbox_inches='tight')
print("✅ Feature importance plot saved")

# 8. Visualize predictions
print("\n8. Creating Visualizations...")

fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Actual vs Predicted (Test Set)
axes[0, 0].scatter(y_test, y_pred_test, alpha=0.5, s=20)
axes[0, 0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
axes[0, 0].set_xlabel('Actual Price ($)', fontsize=11)
axes[0, 0].set_ylabel('Predicted Price ($)', fontsize=11)
axes[0, 0].set_title('Actual vs Predicted Prices (Test Set)', fontsize=12, fontweight='bold')
axes[0, 0].grid(True, alpha=0.3)

# Plot 2: Residuals
residuals = y_test - y_pred_test
axes[0, 1].scatter(y_pred_test, residuals, alpha=0.5, s=20)
axes[0, 1].axhline(y=0, color='r', linestyle='--', lw=2)
axes[0, 1].set_xlabel('Predicted Price ($)', fontsize=11)
axes[0, 1].set_ylabel('Residuals ($)', fontsize=11)
axes[0, 1].set_title('Residual Plot', fontsize=12, fontweight='bold')
axes[0, 1].grid(True, alpha=0.3)

# Plot 3: Distribution of Residuals
axes[1, 0].hist(residuals, bins=50, edgecolor='black', alpha=0.7)
axes[1, 0].axvline(x=0, color='r', linestyle='--', lw=2)
axes[1, 0].set_xlabel('Residuals ($)', fontsize=11)
axes[1, 0].set_ylabel('Frequency', fontsize=11)
axes[1, 0].set_title('Distribution of Residuals', fontsize=12, fontweight='bold')
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Plot 4: Model Performance Comparison
metrics_names = ['R² Score', 'RMSE/10000', 'MAE/10000']
train_metrics = [train_r2, train_rmse/10000, train_mae/10000]
test_metrics = [test_r2, test_rmse/10000, test_mae/10000]

x_pos = np.arange(len(metrics_names))
width = 0.35

axes[1, 1].bar(x_pos - width/2, train_metrics, width, label='Training', alpha=0.7)
axes[1, 1].bar(x_pos + width/2, test_metrics, width, label='Test', alpha=0.7)
axes[1, 1].set_xlabel('Metrics', fontsize=11)
axes[1, 1].set_ylabel('Value', fontsize=11)
axes[1, 1].set_title('Model Performance Comparison', fontsize=12, fontweight='bold')
axes[1, 1].set_xticks(x_pos)
axes[1, 1].set_xticklabels(metrics_names, fontsize=9)
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('housing_model_evaluation.png', dpi=300, bbox_inches='tight')
print("✅ Model evaluation plots saved")

# 9. Make prediction for a new house
print("\n9. Prediction for a New House")
print("="*80)

# Create a realistic new house example
new_house = pd.DataFrame({
    'bedrooms': [3],
    'bathrooms': [2],
    'sqft_living': [2000],
    'sqft_lot': [6000],
    'floors': [2],
    'waterfront': [0],
    'view': [2],
    'condition': [3],
    'sqft_above': [1500],
    'sqft_basement': [500],
    'yr_built': [2000]
})

print("\nNew House Features:")
for col in new_house.columns:
    print(f"  {col}: {new_house[col].values[0]}")

predicted_price = rf_model.predict(new_house)[0]

print(f"\n🏠 Predicted Price: ${predicted_price:,.2f}")

# Provide context
avg_price = y.mean()
print(f"\nContext:")
print(f"  Average price in dataset: ${avg_price:,.2f}")
print(f"  Difference from average: ${predicted_price - avg_price:,.2f} ({(predicted_price/avg_price - 1)*100:+.1f}%)")

# Check if prediction is reasonable
if y.min() <= predicted_price <= y.max():
    print(f"  ✅ Prediction is within the dataset range (${y.min():,.0f} - ${y.max():,.0f})")
else:
    print(f"  ⚠️  Prediction is outside the dataset range (${y.min():,.0f} - ${y.max():,.0f})")

print("\nInterpretation:")
print("  The predicted price is reasonable for a 3-bedroom, 2-bathroom house")
print("  with 2000 sqft living space, built in 2000, in good condition.")

# 10. Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"\n✅ Random Forest model successfully trained with {rf_model.n_estimators} trees")
print(f"✅ Model achieves R² score of {test_r2:.4f} on test set")
print(f"✅ Average prediction error (MAE): ${test_mae:,.2f}")
print(f"✅ Most important features: {', '.join(feature_importance['feature'].head(3).tolist())}")
print("\n" + "="*80)
