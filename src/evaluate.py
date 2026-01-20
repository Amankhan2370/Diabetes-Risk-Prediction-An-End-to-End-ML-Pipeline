"""
Evaluation module for calculating test accuracy
"""

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model on test data and calculate accuracy
    
    Args:
        model: Trained decision tree model
        X_test (pandas.DataFrame): Test features
        y_test (pandas.Series): Test labels
        
    Returns:
        float: Test accuracy
    """
    y_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_pred)
    
    return test_accuracy, y_pred


def print_evaluation_results(model, X_test, y_test):
    """
    Print detailed evaluation results
    
    Args:
        model: Trained decision tree model
        X_test (pandas.DataFrame): Test features
        y_test (pandas.Series): Test labels
    """
    test_accuracy, y_pred = evaluate_model(model, X_test, y_test)
    
    print("\n" + "="*50)
    print("EVALUATION RESULTS ON TEST DATA")
    print("="*50)
    print(f"\nTest Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)
    
    return test_accuracy

