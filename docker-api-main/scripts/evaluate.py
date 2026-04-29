import pandas as pd
import os
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
# Paths
y_path = "features/y.csv"
pred_path = "results/predictions.csv"
eval_path = "results/evaluation.txt"

os.makedirs(os.path.dirname(eval_path), exist_ok=True)
y_true = pd.read_csv(y_path)
y_pred = pd.read_csv(pred_path)

# Compute metrics
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred)
recall = recall_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)

# Save metrics to text file
with open(eval_path, 'w') as f:
    f.write(f"Accuracy: {accuracy:.4f}\n")
    f.write(f"Precision: {precision:.4f}\n")
    f.write(f"Recall: {recall:.4f}\n")
    f.write(f"F1 Score: {f1:.4f}\n")

print(f"Evaluation metrics saved to {eval_path}")
