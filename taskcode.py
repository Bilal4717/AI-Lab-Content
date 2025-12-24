import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

train_df = pd.read_csv('fire_risk_train.csv')
test_df = pd.read_csv('fire_risk_test.csv')


features = ['temperature_C', 'humidity_percent', 'wind_speed_kmph', 
            'air_quality_index', 'vegetation_index', 'emergency_response_time_min']
target = 'fire_risk_score'

X = train_df[features]
y = train_df[target]

# ==========================================
# 2. Exploratory Data Analysis (EDA)
# ==========================================
def perform_eda(df):
    print("--- Correlation with Fire Risk Score ---")
    numeric_df = df.select_dtypes(include=[np.number])
    correlations = numeric_df.corr()[target].sort_values(ascending=False)
    print(correlations)

    # Plotting Correlation Heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.savefig('correlation_heatmap.png')
    
    # Plotting Feature Distributions vs Target
    plt.figure(figsize=(15, 10))
    for i, col in enumerate(features, 1):
        plt.subplot(2, 3, i)
        sns.scatterplot(data=df, x=col, y=target, alpha=0.5)
        plt.title(f'{col} vs Risk Score')
    plt.tight_layout()
    plt.savefig('feature_plots.png')

perform_eda(train_df)

# Split data for validation
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# ==========================================
# 3. Task 2 & 3: Linear & Multiple Regression
# ==========================================
# Function to evaluate and print metrics
def evaluate_model(name, y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_true, y_pred)
    print(f"\n[{name} Metrics]")
    print(f"MSE:  {mse:.4f}")
    print(f"MAE:  {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2:   {r2:.4f}")

# Simple Linear Regression (using best feature: vegetation_index)
simple_model = LinearRegression()
simple_model.fit(X_train[['vegetation_index']], y_train)
y_pred_simple = simple_model.predict(X_val[['vegetation_index']])
evaluate_model("Simple Linear Regression", y_val, y_pred_simple)

# Multiple Variable Regression
multi_model = LinearRegression()
multi_model.fit(X_train, y_train)
y_pred_multi = multi_model.predict(X_val)
evaluate_model("Multiple Variable Regression", y_val, y_pred_multi)

# ==========================================
# 4. Task 4: Polynomial Regression
# ==========================================
# Building a pipeline to include scaling and polynomial features
poly_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('poly', PolynomialFeatures(degree=2)),
    ('model', LinearRegression())
])

poly_pipeline.fit(X_train, y_train)
y_pred_poly = poly_pipeline.predict(X_val)
evaluate_model("Polynomial Regression (Degree 2)", y_val, y_pred_poly)

# ==========================================
# 5. Task 5: Final Prediction Pipeline
# ==========================================
# Final pipeline: Best performing model was Multiple Linear Regression
final_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])

# Training on the complete training dataset
final_pipeline.fit(X, y)

# Prediction function for user input
def predict_fire_risk_score(temp, hum, wind, aqi, veg, res_time):
    user_data = pd.DataFrame([[temp, hum, wind, aqi, veg, res_time]], columns=features)
    prediction = final_pipeline.predict(user_data)[0]
    return np.clip(prediction, 0, 100) # Ensure score is within 0-100

# Predict on test set and save
test_features = test_df[features]
test_preds = final_pipeline.predict(test_features)
submission = pd.DataFrame({'fire_risk_score': test_preds})
submission.to_csv('fire_risk_submission.csv', index=False)

print("\n--- Final Model Training Complete ---")
print("Test predictions saved to 'fire_risk_submission.csv'")

# Example Usage
example_score = predict_fire_risk_score(30.5, 20.0, 5.2, 55.0, 0.8, 2.5)
print(f"Example Prediction for High-Heat Scenario: {example_score:.2f}")