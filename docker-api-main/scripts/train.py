import pandas as pd
import os
import joblib
from sklearn.ensemble import RandomForestClassifier

# Paths
X_path = "features/X.csv"
y_path = "features/y.csv"
model_path = "models/random_forest_model.pkl"
os.makedirs(os.path.dirname(model_path), exist_ok=True)

X = pd.read_csv(X_path)
y = pd.read_csv(y_path)

# Random Forest Classifier
rf = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the model
rf.fit(X, y.values.ravel())  # y.values.ravel() ensures correct shape

# Save the trained model
joblib.dump(rf, model_path)

print(f"Random Forest model trained and saved to {model_path}")
