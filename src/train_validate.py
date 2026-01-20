"""
Training and validation module for hyperparameter tuning
"""

import itertools
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from src.config import HYPERPARAMETER_RANGES


def generate_hyperparameter_combinations():
    """
    Generate all combinations of hyperparameters
    
    Returns:
        list: List of dictionaries, each containing a hyperparameter combination
    """
    keys = list(HYPERPARAMETER_RANGES.keys())
    values = [HYPERPARAMETER_RANGES[key] for key in keys]
    
    combinations = []
    for combo in itertools.product(*values):
        params = dict(zip(keys, combo))
        combinations.append(params)
    
    return combinations


def train_and_validate(X_train, y_train, X_val, y_val):
    """
    Train decision trees with different hyperparameter combinations
    and select the best one based on validation accuracy
    
    Args:
        X_train (pandas.DataFrame): Training features
        y_train (pandas.Series): Training labels
        X_val (pandas.DataFrame): Validation features
        y_val (pandas.Series): Validation labels
        
    Returns:
        tuple: (best_model, best_params, best_val_accuracy, all_results)
    """
    combinations = generate_hyperparameter_combinations()
    
    best_model = None
    best_params = None
    best_val_accuracy = 0.0
    all_results = []
    
    for i, params in enumerate(combinations, 1):
        # Create decision tree with Gini impurity
        clf = DecisionTreeClassifier(
            criterion='gini',
            max_depth=params['max_depth'],
            min_samples_split=params['min_samples_split'],
            min_samples_leaf=params['min_samples_leaf'],
            min_impurity_decrease=params['min_impurity_decrease'],
            ccp_alpha=params['ccp_alpha'],
            random_state=42
        )
        
        # Train the model
        clf.fit(X_train, y_train)
        
        # Evaluate on validation set
        y_val_pred = clf.predict(X_val)
        val_accuracy = accuracy_score(y_val, y_val_pred)
        
        all_results.append({
            'params': params,
            'val_accuracy': val_accuracy
        })
        
        # Update best model
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_params = params
            best_model = clf
    
    return best_model, best_params, best_val_accuracy, all_results


if __name__ == "__main__":
    from src.data_loader import load_diabetes_data
    from src.split_data import split_data
    import os
    
    # Test the training and validation
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    data_path = os.path.join(project_dir, "data", "diabetes.csv")
    
    df = load_diabetes_data(data_path)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    
    X_train, X_test, X_val, y_train, y_test, y_val = split_data(X, y)
    
    best_model, best_params, best_val_accuracy, all_results = train_and_validate(
        X_train, y_train, X_val, y_val
    )
    
    print(f"\nTraining complete!")
    print(f"Best model validation accuracy: {best_val_accuracy:.4f}")

