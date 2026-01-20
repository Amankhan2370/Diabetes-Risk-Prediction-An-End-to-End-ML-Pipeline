"""
Rule extraction module for extracting decision rules from the tree
"""

import numpy as np

# Use constant value for TREE_UNDEFINED to avoid private module access
TREE_UNDEFINED = -2


def print_rules_tree_format(model, feature_names):
    """
    Print decision tree rules in the tree format
    
    Args:
        model: Trained decision tree model
        feature_names: List of feature names
    """
    tree_ = model.tree_
    feature_name = [
        feature_names[i] if i != TREE_UNDEFINED else "undefined!"
        for i in tree_.feature
    ]
    
    def recurse(node, depth):
        # Build indent pattern:
        # depth 0: "|---" 
        # depth 1: "|    |---"
        # depth 2: "|    |    |---"
        if depth == 0:
            prefix = "|---"
        else:
            # For depth > 0: "|    " repeated depth times, then "|---"
            prefix = "|    " * depth + "|---"
        
        if tree_.feature[node] != TREE_UNDEFINED:
            name = feature_name[node]
            threshold = tree_.threshold[node]
            
            # Left child (<= threshold)
            print(f"{prefix} {name} <= {threshold:.4f}")
            recurse(tree_.children_left[node], depth + 1)
            
            # Right child (> threshold)
            print(f"{prefix} {name} > {threshold:.4f}")
            recurse(tree_.children_right[node], depth + 1)
        else:
            # Leaf node
            value = tree_.value[node][0]
            class_pred = int(np.argmax(value))
            print(f"{prefix} class: {class_pred}")
    
    recurse(0, 0)


def print_rules(model, feature_names, n_rules=3):
    """
    Print extracted rules from the decision tree in tree format
    
    Args:
        model: Trained decision tree model
        feature_names: List of feature names
        n_rules (int): Not used, kept for compatibility
    """
    print("Decision Tree Rules:\n")
    print_rules_tree_format(model, feature_names)

