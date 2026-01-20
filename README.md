# Diabetes Risk Prediction: An End-to-End Machine Learning Pipeline

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8.0-orange.svg)](https://scikit-learn.org/)
[![pandas](https://img.shields.io/badge/pandas-2.3.3-green.svg)](https://pandas.pydata.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-ready machine learning pipeline for diabetes risk prediction using optimized decision tree classifiers. This project demonstrates advanced techniques in hyperparameter optimization, model validation, and interpretable machine learning.

## 🎯 Project Overview

This end-to-end ML pipeline implements a comprehensive diabetes risk prediction system that:

- **Optimizes Decision Trees** using exhaustive hyperparameter search across multiple dimensions
- **Implements Robust Validation** with a three-way data split (train/test/validation)
- **Ensures Model Interpretability** through decision rule extraction and visualization
- **Follows Best Practices** in ML engineering with modular, maintainable code architecture

## ✨ Key Features

### 🔬 Advanced Hyperparameter Optimization
- **Exhaustive Grid Search**: Evaluates all 32 combinations of hyperparameters
- **Multi-dimensional Search Space**: Optimizes across 5 critical decision tree parameters
- **Validation-based Selection**: Uses dedicated validation set for unbiased hyperparameter selection

### 📊 Rigorous Model Validation
- **Three-way Data Split**: 72% training, 20% testing, 8% validation
- **Stratified Sampling**: Maintains class distribution across all splits
- **Performance Metrics**: Comprehensive accuracy reporting on validation and test sets

### 🌳 Interpretable Machine Learning
- **Decision Rule Extraction**: Human-readable decision tree rules
- **Feature Importance**: Identifies key factors in diabetes risk prediction
- **Transparent Model**: Full visibility into model decision-making process

### 🏗️ Production-Ready Architecture
- **Modular Design**: Clean separation of concerns across data loading, preprocessing, training, and evaluation
- **Configuration Management**: Centralized hyperparameter and experiment configuration
- **Reproducibility**: Deterministic results with random state control

## 🛠️ Technical Stack

- **Python 3.11+**: Modern Python with type hints and best practices
- **scikit-learn 1.8.0**: State-of-the-art machine learning algorithms
- **pandas 2.3.3**: Efficient data manipulation and analysis
- **numpy 2.4.1**: Numerical computations and array operations

## 📁 Project Structure

```
diabetes_decision_tree_project/
│
├── data/
│   └── diabetes.csv              # Dataset (not included in repo)
│
├── src/
│   ├── __init__.py               # Package initialization
│   ├── config.py                 # Hyperparameter configuration
│   ├── data_loader.py            # Data loading and preprocessing
│   ├── split_data.py             # Stratified train/test/validation split
│   ├── train_validate.py         # Model training and hyperparameter optimization
│   ├── evaluate.py               # Model evaluation and metrics
│   └── extract_rules.py          # Decision tree rule extraction
│
├── main.py                       # Main execution pipeline
├── requirements.txt              # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # Project documentation
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11 or higher
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/Amankhan2370/Diabetes-Risk-Prediction-An-End-to-End-ML-Pipeline.git
cd Diabetes-Risk-Prediction-An-End-to-End-ML-Pipeline
```

2. **Create virtual environment** (recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Prepare your dataset**
   - Place your diabetes dataset CSV file in the `data/` directory
   - Ensure the CSV contains the following columns:
     - Features: `Glucose`, `BMI`, `Age` (or standard diabetes features)
     - Target: `Outcome` (binary: 0 = Non-Diabetic, 1 = Diabetic)

### Usage

Run the complete ML pipeline:

```bash
python main.py
```

The pipeline will:
1. ✅ Load and preprocess the diabetes dataset
2. ✅ Split data into train/test/validation sets (72/20/8)
3. ✅ Train 32 models with different hyperparameter combinations
4. ✅ Select the best model based on validation accuracy
5. ✅ Evaluate the best model on the test set
6. ✅ Extract and display decision tree rules

## 📈 Model Performance

### Hyperparameter Search Space

The pipeline optimizes across the following hyperparameter ranges:

| Hyperparameter | Range | Description |
|---------------|-------|-------------|
| `max_depth` | [3, 5] | Maximum depth of the decision tree |
| `min_samples_split` | [5, 10] | Minimum samples required to split a node |
| `min_samples_leaf` | [3, 5] | Minimum samples required in a leaf node |
| `min_impurity_decrease` | [0.01, 0.001] | Minimum impurity decrease for a split |
| `ccp_alpha` | [0.001, 0.0001] | Complexity parameter for pruning |

### Evaluation Metrics

- **Validation Accuracy**: Best model performance on validation set
- **Test Accuracy**: Unbiased performance estimate on held-out test set
- **Decision Rules**: Interpretable rules extracted from the optimized tree

### Sample Output

```
Best Validation Accuracy: 0.7000

Best Hyperparameters:
{'max_depth': 3, 'min_samples_split': 5, 'min_samples_leaf': 3, 
 'min_impurity_decrease': 0.01, 'ccp_alpha': 0.001}

Test Accuracy: 0.7308

Decision Tree Rules:
|--- BMI <= 29.4500
|    |--- Age <= 49.5000
|    |    |--- class: 0
|    |--- Age > 49.5000
|    |    |--- Glucose <= 136.5000
|    |    |    |--- class: 1
...
```

## 🧪 Methodology

### Data Splitting Strategy

- **Training Set (72%)**: Used to train the decision tree models
- **Validation Set (8%)**: Used exclusively for hyperparameter selection
- **Test Set (20%)**: Used only for final model evaluation

This strategy prevents data leakage and provides unbiased performance estimates.

### Hyperparameter Optimization

The pipeline uses **exhaustive grid search** to evaluate all possible combinations:

- **Total Combinations**: 2 × 2 × 2 × 2 × 2 = **32 models**
- **Selection Criterion**: Highest validation accuracy
- **Impurity Measure**: Gini index for node splitting

### Model Interpretability

The decision tree structure provides:
- **Feature Importance**: Understanding which features drive predictions
- **Decision Rules**: Clear if-then rules for diabetes risk assessment
- **Visual Tree Structure**: Hierarchical representation of decision logic

## 📚 Core Modules

### `config.py`
Centralized configuration management for hyperparameter ranges and data splitting ratios.

### `data_loader.py`
Robust data loading with error handling and dataset validation.

### `split_data.py`
Stratified data splitting ensuring balanced class distribution across all sets.

### `train_validate.py`
Model training and hyperparameter optimization with progress tracking.

### `evaluate.py`
Comprehensive model evaluation including accuracy metrics and detailed reporting.

### `extract_rules.py`
Decision tree rule extraction and visualization in human-readable format.

## 🔧 Advanced Features

- **Stratified Splitting**: Maintains class balance across train/test/validation sets
- **Deterministic Results**: Random state control for reproducibility
- **Gini Impurity**: Industry-standard impurity measure for decision trees
- **Cost-Complexity Pruning**: Prevents overfitting through ccp_alpha parameter
- **Modular Architecture**: Easy to extend and modify individual components

## 📊 Performance Considerations

- **Efficient Grid Search**: Evaluates all hyperparameter combinations systematically
- **Memory Efficient**: Processes data in memory without streaming overhead
- **Fast Training**: Decision trees train quickly on moderate-sized datasets
- **Scalable Design**: Architecture supports larger datasets with minimal modifications

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👤 Author

**Aman Khan**

- GitHub: [@Amankhan2370](https://github.com/Amankhan2370)
- Project Link: [https://github.com/Amankhan2370/Diabetes-Risk-Prediction-An-End-to-End-ML-Pipeline](https://github.com/Amankhan2370/Diabetes-Risk-Prediction-An-End-to-End-ML-Pipeline)

## 🙏 Acknowledgments

- scikit-learn team for the excellent ML library
- pandas team for powerful data manipulation tools
- The open-source ML community for inspiration and best practices

## 📞 Contact

For questions, suggestions, or collaboration opportunities, please open an issue on GitHub.

---

⭐ If you find this project helpful, please consider giving it a star!
