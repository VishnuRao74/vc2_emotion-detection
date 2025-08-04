import os
import numpy as np
import pandas as pd
import pickle
import logging
import yaml
from typing import Tuple
from sklearn.ensemble import RandomForestClassifier

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/modelling.log"),
        logging.StreamHandler()
    ]
)

def load_params(params_path: str = 'params.yaml') -> dict:
    """Load parameters from a YAML file."""
    try:
        with open(params_path, 'r') as file:
            params = yaml.safe_load(file)
        logging.info(f"Parameters loaded from {params_path}")
        return params
    except Exception as e:
        logging.error(f"Failed to load parameters: {e}")
        raise

def load_data(train_path: str, test_path: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load training and testing data from CSV files."""
    try:
        train_data = pd.read_csv(train_path)
        test_data = pd.read_csv(test_path)
        logging.info(f"Loaded train data from {train_path} and test data from {test_path}")
        return train_data, test_data
    except Exception as e:
        logging.error(f"Failed to load data: {e}")
        raise

def prepare_features_labels(df: pd.DataFrame, label_col: str = 'sentiment') -> Tuple[np.ndarray, np.ndarray]:
    """Separate features and labels from DataFrame."""
    try:
        X = df.drop(columns=[label_col]).values
        y = df[label_col].values
        logging.info(f"Prepared features and labels from DataFrame with shape {df.shape}")
        return X, y
    except Exception as e:
        logging.error(f"Failed to prepare features and labels: {e}")
        raise

def train_model(
    X_train: np.ndarray, 
    y_train: np.ndarray, 
    n_estimators: int, 
    max_depth: int
) -> RandomForestClassifier:
    """Train a Random Forest classifier."""
    try:
        model = RandomForestClassifier(n_estimators=n_estimators, random_state=42, max_depth=max_depth)
        model.fit(X_train, y_train)
        logging.info("Random Forest model trained successfully.")
        return model
    except Exception as e:
        logging.error(f"Failed to train model: {e}")
        raise

def save_model(model: RandomForestClassifier, model_path: str = "models/random_forest_model.pkl") -> None:
    """Save the trained model to disk using pickle."""
    try:
        # Ensure the directory exists before saving
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        with open(model_path, "wb") as model_file:
            pickle.dump(model, model_file)
        logging.info(f"Model saved to {model_path}")
    except Exception as e:
        logging.error(f"Failed to save model: {e}")
        raise

def main() -> None:
    """Main function to orchestrate model training and saving."""
    try:
        params = load_params('params.yaml')
        n_estimators = params['modelling']['n_estimators']
        max_depth = params['modelling']['max_depth']

        train_data, test_data = load_data("data/interim/train_bow.csv", "data/interim/test_bow.csv")
        X_train, y_train = prepare_features_labels(train_data, label_col='sentiment')
        model = train_model(X_train, y_train, n_estimators, max_depth)
        save_model(model, "models/random_forest_model.pkl")
        logging.info("Modelling pipeline completed successfully.")
    except Exception as e:
        logging.critical(f"Modelling pipeline failed: {e}")

if __name__ == "__main__":
    main()