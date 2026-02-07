"""
=============================================================================
DECISION TREE CLASSIFICATION
=============================================================================
This module implements decision tree classifiers using scikit-learn with
both Entropy (Information Gain) and Gini Index splitting criteria.

Dataset: Iris Dataset (built-in scikit-learn dataset)
    - 150 samples, 4 features, 3 classes
    - Features: sepal length, sepal width, petal length, petal width
    - Classes: Setosa, Versicolor, Virginica
=============================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "classification")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_prepare_data():
    """Load the Iris dataset and split into training and testing sets."""
    iris = load_iris()
    X, y = iris.data, iris.target
    feature_names = iris.feature_names
    class_names = iris.target_names

    print("=" * 65)
    print("DATASET OVERVIEW: Iris Dataset")
    print("=" * 65)
    print(f"  Total samples       : {X.shape[0]}")
    print(f"  Number of features  : {X.shape[1]}")
    print(f"  Feature names       : {feature_names}")
    print(f"  Class names         : {list(class_names)}")
    print(f"  Class distribution  : {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"\n  Training samples    : {X_train.shape[0]}")
    print(f"  Testing samples     : {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test, feature_names, class_names


def train_and_evaluate(X_train, X_test, y_train, y_test, criterion, class_names):
    """
    Train a decision tree classifier and evaluate its performance.

    Parameters
    ----------
    criterion : str
        Splitting criterion - 'entropy' or 'gini'.

    Returns
    -------
    DecisionTreeClassifier
        The trained classifier.
    """
    print(f"\n{'=' * 65}")
    print(f"DECISION TREE CLASSIFIER - Criterion: {criterion.upper()}")
    print(f"{'=' * 65}")

    # Build the classifier
    clf = DecisionTreeClassifier(criterion=criterion, random_state=42)
    clf.fit(X_train, y_train)

    # Predictions
    y_pred = clf.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n  Accuracy: {accuracy:.4f}")
    print(f"\n  Tree Depth : {clf.get_depth()}")
    print(f"  Leaf Nodes : {clf.get_n_leaves()}")

    # Cross-validation
    cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='accuracy')
    print(f"\n  5-Fold Cross-Validation Accuracy:")
    print(f"    Mean : {cv_scores.mean():.4f}")
    print(f"    Std  : {cv_scores.std():.4f}")

    # Classification report
    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=class_names, digits=4))

    return clf


def plot_confusion_matrices(clfs, X_test, y_test, class_names):
    """Plot confusion matrices for both criteria side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, (criterion, clf) in zip(axes, clfs.items()):
        y_pred = clf.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        disp = ConfusionMatrixDisplay(
            confusion_matrix=cm, display_labels=class_names
        )
        disp.plot(ax=ax, cmap='Blues', colorbar=False)
        ax.set_title(f"Confusion Matrix ({criterion.capitalize()})", fontsize=13)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "confusion_matrices.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")


def compare_criteria(clfs, X_test, y_test):
    """Compare Entropy and Gini classifiers."""
    print(f"\n{'=' * 65}")
    print("COMPARISON: Entropy vs Gini Index")
    print(f"{'=' * 65}")

    print(f"\n  {'Metric':<25} {'Entropy':>10} {'Gini':>10}")
    print(f"  {'-' * 45}")

    for metric_name, metric_fn in [("Accuracy", accuracy_score)]:
        entropy_score = metric_fn(y_test, clfs['entropy'].predict(X_test))
        gini_score = metric_fn(y_test, clfs['gini'].predict(X_test))
        print(f"  {metric_name:<25} {entropy_score:>10.4f} {gini_score:>10.4f}")

    print(f"  {'Tree Depth':<25} {clfs['entropy'].get_depth():>10} "
          f"{clfs['gini'].get_depth():>10}")
    print(f"  {'Leaf Nodes':<25} {clfs['entropy'].get_n_leaves():>10} "
          f"{clfs['gini'].get_n_leaves():>10}")


def main():
    """Main function to run the classification decision tree pipeline."""
    # Step 1: Load and prepare data
    X_train, X_test, y_train, y_test, feature_names, class_names = (
        load_and_prepare_data()
    )

    # Step 2: Train with both criteria
    clfs = {}
    for criterion in ['entropy', 'gini']:
        clfs[criterion] = train_and_evaluate(
            X_train, X_test, y_train, y_test, criterion, class_names
        )

    # Step 3: Compare criteria
    compare_criteria(clfs, X_test, y_test)

    # Step 4: Visualize confusion matrices
    plot_confusion_matrices(clfs, X_test, y_test, class_names)

    # Step 5: Visualize the Gini-based tree (default in sklearn)
    print(f"\n{'=' * 65}")
    print("DECISION TREE VISUALIZATION (Gini)")
    print(f"{'=' * 65}")
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        clfs['gini'],
        feature_names=feature_names,
        class_names=list(class_names),
        filled=True,
        rounded=True,
        fontsize=10,
        ax=ax,
    )
    ax.set_title("Decision Tree Classifier (Gini Index) - Iris Dataset", fontsize=16)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "tree_gini.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    # Step 6: Visualize the Entropy-based tree
    print(f"\n{'=' * 65}")
    print("DECISION TREE VISUALIZATION (Entropy)")
    print(f"{'=' * 65}")
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        clfs['entropy'],
        feature_names=feature_names,
        class_names=list(class_names),
        filled=True,
        rounded=True,
        fontsize=10,
        ax=ax,
    )
    ax.set_title(
        "Decision Tree Classifier (Entropy / Info Gain) - Iris Dataset", fontsize=16
    )
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "tree_entropy.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    return clfs


if __name__ == "__main__":
    main()
