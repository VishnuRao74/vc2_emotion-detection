import numpy as np
import pandas as pd
import os
import yaml
import logging

from typing import Tuple
from sklearn.model_selection import train_test_split

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("logs/data_ingestion.log"),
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

def load_dataset(url: str) -> pd.DataFrame:
    """Load dataset from a remote CSV file."""
    try:
        df = pd.read_csv(url)
        logging.info(f"Dataset loaded from {url} with shape {df.shape}")
        return df
    except Exception as e:
        logging.error(f"Failed to load dataset: {e}")
        raise

def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the dataset for binary classification."""
    try:
        # Drop the 'tweet_id' column as it is not needed for analysis
        if 'tweet_id' in df.columns:
            df = df.drop(columns=['tweet_id'])
            logging.info("'tweet_id' column dropped.")
        else:
            logging.warning("'tweet_id' column not found in DataFrame.")

        # Filter the dataset to include only 'happiness' and 'sadness' sentiments
        df = df[df['sentiment'].isin(['happiness', 'sadness'])]
        logging.info("Filtered dataset for 'happiness' and 'sadness' sentiments.")

        # Encode 'happiness' as 1 and 'sadness' as 0 for binary classification
        df['sentiment'] = df['sentiment'].replace({'happiness': 1, 'sadness': 0})
        logging.info("Encoded 'happiness' as 1 and 'sadness' as 0.")

        return df
    except Exception as e:
        logging.error(f"Error during preprocessing: {e}")
        raise

def split_data(
    df: pd.DataFrame, 
    test_size: float, 
    random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split the data into training and testing sets."""
    try:
        train_data, test_data = train_test_split(df, test_size=test_size, random_state=random_state)
        logging.info(f"Data split into train ({train_data.shape}) and test ({test_data.shape}) sets.")
        return train_data, test_data
    except Exception as e:
        logging.error(f"Error during train-test split: {e}")
        raise

def save_data(train_data: pd.DataFrame, test_data: pd.DataFrame, output_dir: str = 'data/raw') -> None:
    """Save the training and testing data to CSV files."""
    try:
        os.makedirs(output_dir, exist_ok=True)
        train_path = os.path.join(output_dir, 'train.csv')
        test_path = os.path.join(output_dir, 'test.csv')
        train_data.to_csv(train_path, index=False)
        test_data.to_csv(test_path, index=False)
        logging.info(f"Train and test data saved to {output_dir}")
    except Exception as e:
        logging.error(f"Error saving data: {e}")
        raise

def main() -> None:
    """Main function to orchestrate data ingestion."""
    try:
        params = load_params('params.yaml')
        test_size = params['data_ingestion']['test_size']
        url = 'https://raw.githubusercontent.com/campusx-official/jupyter-masterclass/main/tweet_emotions.csv'

        df = load_dataset(url)
        processed_df = preprocess_data(df)
        train_data, test_data = split_data(processed_df, test_size)
        save_data(train_data, test_data)
        logging.info("Data ingestion pipeline completed successfully.")
    except Exception as e:
        logging.critical(f"Data ingestion pipeline failed: {e}")

if __name__ == "__main__":
    main()