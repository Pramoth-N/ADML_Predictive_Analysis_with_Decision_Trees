# Predictive Analysis with Decision Trees

Decision tree implementation for classification and regression tasks, with pruning optimization and visualization.

## Project Structure

```
project/
├── decision_tree_report.py              # Theory: entropy, Gini index, information gain
├── classification_tree.py               # Classification using Iris dataset
├── regression_tree.py                   # Regression using California Housing dataset
├── pruning_optimization.py              # Pre-pruning & post-pruning (Breast Cancer dataset)
├── visualization_feature_importance.py  # Tree visualization & feature importance
├── generate_pdf.py                      # Compile all output images into a PDF report
├── .gitignore
├── README.md
└── output/                              # Generated outputs (auto-created on run)
    ├── classification/
    ├── regression/
    ├── pruning/
    ├── visualization/
    └── decision_tree_report.pdf
```

## Requirements

- Python 3.8+
- scikit-learn
- matplotlib
- numpy

### Install

```bash
pip install scikit-learn matplotlib numpy
```

## How to Run

Run each module independently:

```bash
python decision_tree_report.py
python classification_tree.py
python regression_tree.py
python pruning_optimization.py
python visualization_feature_importance.py
```

Generate the PDF report (requires all modules to be run first):

```bash
python generate_pdf.py
```

All output images are saved to the `output/` directory, organized by module.

## Modules

### 1. Decision Tree Report (`decision_tree_report.py`)

- Explains entropy, Gini index, and information gain with formulas
- Demonstrates calculations with working examples
- Covers pre-pruning and post-pruning theory

### 2. Classification Tree (`classification_tree.py`)

- Dataset: Iris (150 samples, 4 features, 3 classes)
- Trains trees using both Entropy and Gini criteria
- 5-fold cross-validation
- Outputs: confusion matrices, tree visualizations, criteria comparison

### 3. Regression Tree (`regression_tree.py`)

- Dataset: California Housing (20,640 samples, 8 features)
- Depth analysis to find optimal `max_depth`
- Outputs: depth vs RMSE curve, actual vs predicted scatter, tree visualization

### 4. Pruning Optimization (`pruning_optimization.py`)

- Dataset: Breast Cancer Wisconsin (569 samples, 30 features)
- Pre-pruning: `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_leaf_nodes`
- Post-pruning: cost complexity pruning (`ccp_alpha`) with cross-validation
- Outputs: parameter analysis plots, strategy comparison bar chart, optimized tree

### 5. Visualization & Feature Importance (`visualization_feature_importance.py`)

- Tree visualization using matplotlib and Graphviz (DOT export)
- Text-based tree representation
- Feature importance bar charts (Iris and Breast Cancer)
- Feature importance comparison across tree configurations
- 2D decision boundary plot

### 6. PDF Report Generator (`generate_pdf.py`)

- Compiles all 20 output images into a single PDF
- Organized with title page and section dividers
