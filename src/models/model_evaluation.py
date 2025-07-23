from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
import pandas as pd
import pickle
import json

# Load the trained Random Forest model from disk
model  = pickle.load(open("models/random_forest_model.pkl", "rb"))

# Load the test data (Bag of Words features)
test_data = pd.read_csv("data/interim/test_bow.csv")
X_test = test_data.drop(columns=['sentiment']).values  # Fixed here
y_test = test_data['sentiment'].values

# Predict the labels for the test data
y_pred = model.predict(X_test)

# Calculate evaluation metrics for the model
metrics = {
    "accuracy": accuracy_score(y_test, y_pred),
    "precision": precision_score(y_test, y_pred),
    "recall": recall_score(y_test, y_pred),
    "roc_auc": roc_auc_score(y_test, y_pred)
}

# Save the evaluation metrics to a JSON file
with open("reports/metrics.json", "w") as metrics_file:
    json.dump(metrics, metrics_file, indent=4)
