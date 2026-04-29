import pandas as pd
import os
import joblib

# Paths
X_path = "features/X.csv"
model_path = "models/random_forest_model.pkl"
pred_path = "results/predictions.csv"

os.makedirs(os.path.dirname(pred_path), exist_ok=True)

X = pd.read_csv(X_path)
rf = joblib.load(model_path)

# Generate predictions
predictions = rf.predict(X)

# Save predictions
pd.DataFrame({'Prediction': predictions}).to_csv(pred_path, index=False)

print(f"Predictions saved to {pred_path}")
