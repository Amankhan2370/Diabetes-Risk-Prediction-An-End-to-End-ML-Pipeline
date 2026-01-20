"""
Configuration file for hyperparameter ranges
"""

HYPERPARAMETER_RANGES = {
    'max_depth': [3, 5],
    'min_samples_split': [5, 10],
    'min_samples_leaf': [3, 5],
    'min_impurity_decrease': [0.01, 0.001],
    'ccp_alpha': [0.001, 0.0001]
}

# Data split ratios
TRAIN_RATIO = 0.72
TEST_RATIO = 0.20
VALIDATION_RATIO = 0.08

# Random state for reproducibility
RANDOM_STATE = 42

