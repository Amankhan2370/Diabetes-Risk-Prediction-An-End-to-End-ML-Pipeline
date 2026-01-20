"""
Data splitting module for train/test/validation split
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import TRAIN_RATIO, TEST_RATIO, VALIDATION_RATIO, RANDOM_STATE


def split_data(X, y):
    """
    Split data into train (72%), test (20%), and validation (8%) sets
    
    Args:
        X (pandas.DataFrame): Feature matrix
        y (pandas.Series): Target vector
        
    Returns:
        tuple: (X_train, X_test, X_val, y_train, y_test, y_val)
    """
    # First split: separate out test set (20%)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, 
        test_size=TEST_RATIO, 
        random_state=RANDOM_STATE,
        stratify=y
    )
    
    # Second split: separate train (72%) and validation (8%) from remaining 80%
    # After taking 20% for test, we have 80% remaining
    # We want 72% train and 8% validation from the original
    # So from the 80% remaining: 72/80 = 0.9 should go to train, 8/80 = 0.1 to validation
    val_size = VALIDATION_RATIO / (TRAIN_RATIO + VALIDATION_RATIO)
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=val_size,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )
    
    return X_train, X_test, X_val, y_train, y_test, y_val


if __name__ == "__main__":
    from src.data_loader import load_diabetes_data
    import os
    
    # Test the data splitter
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, "data", "diabetes.csv")
    
    df = load_diabetes_data(data_path)
    
    # Separate features and target
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    X_train, X_test, X_val, y_train, y_test, y_val = split_data(X, y)
    
    print(f"Original dataset size: {len(df)}")
    print(f"Train set size: {len(X_train)} ({len(X_train)/len(df)*100:.1f}%)")
    print(f"Test set size: {len(X_test)} ({len(X_test)/len(df)*100:.1f}%)")
    print(f"Validation set size: {len(X_val)} ({len(X_val)/len(df)*100:.1f}%)")

