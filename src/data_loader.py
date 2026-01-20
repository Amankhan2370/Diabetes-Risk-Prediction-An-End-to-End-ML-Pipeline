"""
Data loader module for loading diabetes dataset
"""

import pandas as pd
import os


def load_diabetes_data(data_path):
    """
    Load diabetes dataset from CSV file
    
    Args:
        data_path (str): Path to the diabetes.csv file
        
    Returns:
        pandas.DataFrame: Loaded dataset
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    
    df = pd.read_csv(data_path)
    return df


if __name__ == "__main__":
    # Test the data loader
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, "data", "diabetes.csv")
    
    if os.path.exists(data_path):
        df = load_diabetes_data(data_path)
        print(f"Dataset shape: {df.shape}")
        print(f"\nColumn names: {df.columns.tolist()}")
        print(f"\nFirst few rows:")
        print(df.head())
        print(f"\nDataset info:")
        print(df.info())
    else:
        print(f"Dataset not found at {data_path}")

