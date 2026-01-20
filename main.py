"""
Main script to run the diabetes decision tree project
"""

import os
from src.data_loader import load_diabetes_data
from src.split_data import split_data
from src.train_validate import train_and_validate
from src.evaluate import evaluate_model
from src.extract_rules import print_rules


def main():
    """
    Main function to orchestrate the entire pipeline
    """
    # Get project directory
    project_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(project_dir, "data", "diabetes.csv")
    
    # Step 1: Load data
    df = load_diabetes_data(data_path)
    
    # Step 2: Prepare features and target
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    feature_names = X.columns.tolist()
    
    # Step 3: Split data
    X_train, X_test, X_val, y_train, y_test, y_val = split_data(X, y)
    
    # Step 4: Train and validate to find best hyperparameters
    best_model, best_params, best_val_accuracy, all_results = train_and_validate(
        X_train, y_train, X_val, y_val
    )
    
    # Step 5: Evaluate best model on test data
    test_accuracy, _ = evaluate_model(best_model, X_test, y_test)
    
    # Output in expected format
    print(f"Best Validation Accuracy: {best_val_accuracy:.4f}")
    print()
    print("Best Hyperparameters:")
    print(best_params)
    print()
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print()
    
    # Step 6: Extract rules
    print_rules(best_model, feature_names, n_rules=3)
    
    return best_model, best_params, test_accuracy


if __name__ == "__main__":
    main()

