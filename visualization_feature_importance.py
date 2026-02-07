"""
=============================================================================
VISUALIZATION AND FEATURE IMPORTANCE
=============================================================================
This module provides comprehensive visualization of decision trees and
evaluation of feature importance based on tree splits.

Visualizations:
    1. Decision tree structure using matplotlib (plot_tree).
    2. Decision tree structure using Graphviz (export_graphviz).
    3. Feature importance bar chart.
    4. Feature importance comparison across different tree configurations.
    5. Decision boundary visualization (2D projection).

Dataset: Iris Dataset (for clear, interpretable visualizations)
=============================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_iris, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.tree import (
    DecisionTreeClassifier,
    plot_tree,
    export_graphviz,
    export_text,
)
from sklearn.metrics import accuracy_score

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "visualization")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================================================
# 1. TREE VISUALIZATION USING MATPLOTLIB
# =========================================================================
def visualize_tree_matplotlib(clf, feature_names, class_names, title, filename):
    """
    Visualize a decision tree using matplotlib's plot_tree.

    Parameters
    ----------
    clf : DecisionTreeClassifier
        Trained classifier.
    feature_names : list
        Names of the features.
    class_names : list
        Names of the classes.
    title : str
        Title for the plot.
    filename : str
        Filename to save the plot.
    """
    print(f"\n{'=' * 65}")
    print(f"VISUALIZATION: {title}")
    print(f"{'=' * 65}")

    fig, ax = plt.subplots(figsize=(24, 14))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=list(class_names),
        filled=True,
        rounded=True,
        fontsize=9,
        proportion=True,
        impurity=True,
        ax=ax,
    )
    ax.set_title(title, fontsize=18, fontweight='bold')
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")


# =========================================================================
# 2. TREE VISUALIZATION USING GRAPHVIZ (DOT format)
# =========================================================================
def visualize_tree_graphviz(clf, feature_names, class_names, filename):
    """
    Export decision tree in Graphviz DOT format.
    The .dot file can be rendered using: dot -Tpng tree.dot -o tree.png

    Parameters
    ----------
    clf : DecisionTreeClassifier
        Trained classifier.
    feature_names : list
        Names of the features.
    class_names : list
        Names of the classes.
    filename : str
        Filename for the DOT file.
    """
    print(f"\n{'=' * 65}")
    print("GRAPHVIZ EXPORT")
    print(f"{'=' * 65}")

    dot_data = export_graphviz(
        clf,
        out_file=None,
        feature_names=feature_names,
        class_names=list(class_names),
        filled=True,
        rounded=True,
        special_characters=True,
        proportion=True,
        impurity=True,
    )

    # Save the DOT file
    save_path = os.path.join(OUTPUT_DIR, filename)
    with open(save_path, 'w') as f:
        f.write(dot_data)
    print(f"  Saved DOT file: {save_path}")
    print(f"  To render: dot -Tpng {save_path} -o {save_path.replace('.dot', '.png')}")

    # Try to render using graphviz Python package
    try:
        import graphviz
        graph = graphviz.Source(dot_data)
        output_path = save_path.replace('.dot', '')
        graph.render(output_path, format='png', cleanup=True)
        print(f"  Rendered PNG: {output_path}.png")
    except ImportError:
        print("  Note: Install 'graphviz' Python package for auto-rendering.")
        print("        pip install graphviz")


# =========================================================================
# 3. TEXT-BASED TREE REPRESENTATION
# =========================================================================
def visualize_tree_text(clf, feature_names):
    """Print a text-based representation of the decision tree."""
    print(f"\n{'=' * 65}")
    print("TEXT REPRESENTATION OF DECISION TREE")
    print(f"{'=' * 65}")

    tree_text = export_text(clf, feature_names=list(feature_names), decimals=3)
    print(tree_text)


# =========================================================================
# 4. FEATURE IMPORTANCE ANALYSIS
# =========================================================================
def analyze_feature_importance(clf, feature_names, title, filename):
    """
    Analyze and visualize feature importance from a decision tree.

    Feature importance in decision trees is computed as the (normalized)
    total reduction of the criterion (Gini/Entropy) brought by that feature.
    Also known as "Gini importance" or "Mean Decrease in Impurity (MDI)".

    Parameters
    ----------
    clf : DecisionTreeClassifier
        Trained classifier.
    feature_names : list
        Names of the features.
    title : str
        Title for the plot.
    filename : str
        Filename to save the plot.
    """
    print(f"\n{'=' * 65}")
    print(f"FEATURE IMPORTANCE: {title}")
    print(f"{'=' * 65}")

    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]

    print(f"\n  {'Rank':<6} {'Feature':<30} {'Importance':>12}")
    print(f"  {'-' * 48}")
    for rank, idx in enumerate(indices, 1):
        if importances[idx] > 0:
            print(f"  {rank:<6} {feature_names[idx]:<30} {importances[idx]:>12.4f}")

    # Bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    sorted_features = [feature_names[i] for i in indices]
    sorted_importances = importances[indices]

    # Color bars by importance level
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(sorted_features)))

    bars = ax.barh(
        range(len(sorted_features)), sorted_importances,
        color=colors, edgecolor='gray', linewidth=0.5
    )
    ax.set_yticks(range(len(sorted_features)))
    ax.set_yticklabels(sorted_features, fontsize=10)
    ax.set_xlabel("Feature Importance (MDI)", fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(True, alpha=0.3, axis='x')

    # Add value labels
    for bar, val in zip(bars, sorted_importances):
        if val > 0.01:
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}', ha='left', va='center', fontsize=9)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")


# =========================================================================
# 5. FEATURE IMPORTANCE COMPARISON ACROSS CONFIGURATIONS
# =========================================================================
def compare_feature_importance(X_train, y_train, feature_names):
    """
    Compare feature importance across different tree configurations
    (unpruned, depth-limited, post-pruned).
    """
    print(f"\n{'=' * 65}")
    print("COMPARISON: Feature Importance Across Configurations")
    print(f"{'=' * 65}")

    configs = {
        'Unpruned': DecisionTreeClassifier(random_state=42),
        'Depth=3': DecisionTreeClassifier(max_depth=3, random_state=42),
        'Depth=5': DecisionTreeClassifier(max_depth=5, random_state=42),
        'CCP Pruned': DecisionTreeClassifier(ccp_alpha=0.01, random_state=42),
    }

    importance_data = {}
    for name, clf in configs.items():
        clf.fit(X_train, y_train)
        importance_data[name] = clf.feature_importances_

    # Select top features (for readability when many features)
    avg_importance = np.mean(list(importance_data.values()), axis=0)
    top_indices = np.argsort(avg_importance)[-10:][::-1]  # Top 10

    fig, ax = plt.subplots(figsize=(14, 7))
    x = np.arange(len(top_indices))
    width = 0.2

    for i, (name, importances) in enumerate(importance_data.items()):
        ax.bar(x + i * width, importances[top_indices], width, label=name)

    ax.set_xlabel("Feature", fontsize=12)
    ax.set_ylabel("Importance", fontsize=12)
    ax.set_title("Feature Importance Comparison Across Tree Configurations", fontsize=14)
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(
        [feature_names[i] for i in top_indices], rotation=45, ha='right', fontsize=9
    )
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "feature_importance_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")


# =========================================================================
# 6. DECISION BOUNDARY VISUALIZATION (2D)
# =========================================================================
def plot_decision_boundary(X, y, feature_names, class_names, f1_idx, f2_idx):
    """
    Visualize decision boundaries using two features.

    Parameters
    ----------
    X : array-like
        Feature matrix.
    y : array-like
        Target labels.
    feature_names : list
        Names of features.
    class_names : list
        Names of classes.
    f1_idx, f2_idx : int
        Indices of the two features to plot.
    """
    print(f"\n{'=' * 65}")
    print(f"DECISION BOUNDARY: {feature_names[f1_idx]} vs {feature_names[f2_idx]}")
    print(f"{'=' * 65}")

    X_2d = X[:, [f1_idx, f2_idx]]
    clf = DecisionTreeClassifier(max_depth=4, random_state=42)
    clf.fit(X_2d, y)

    # Create mesh grid
    h = 0.02
    x_min, x_max = X_2d[:, 0].min() - 0.5, X_2d[:, 0].max() + 0.5
    y_min, y_max = X_2d[:, 1].min() - 0.5, X_2d[:, 1].max() + 0.5
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h)
    )
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))

    # Decision boundary
    cmap_light = ListedColormap(['#FFAAAA', '#AAFFAA', '#AAAAFF'])
    cmap_bold = ListedColormap(['#FF0000', '#00AA00', '#0000FF'])

    axes[0].contourf(xx, yy, Z, alpha=0.4, cmap=cmap_light)
    scatter = axes[0].scatter(
        X_2d[:, 0], X_2d[:, 1], c=y, cmap=cmap_bold,
        edgecolor='black', s=30, linewidth=0.5
    )
    axes[0].set_xlabel(feature_names[f1_idx], fontsize=12)
    axes[0].set_ylabel(feature_names[f2_idx], fontsize=12)
    axes[0].set_title("Decision Boundary (max_depth=4)", fontsize=14)
    axes[0].legend(
        handles=scatter.legend_elements()[0],
        labels=list(class_names),
        fontsize=10,
    )

    # Corresponding tree
    plot_tree(
        clf,
        feature_names=[feature_names[f1_idx], feature_names[f2_idx]],
        class_names=list(class_names),
        filled=True,
        rounded=True,
        fontsize=8,
        ax=axes[1],
    )
    axes[1].set_title("Corresponding Decision Tree", fontsize=14)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "decision_boundary.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")


def main():
    """Main function to run all visualization and feature importance analyses."""
    # ---- Part A: Iris Dataset (Classification) ----
    print("\n" + "=" * 65)
    print("  PART A: Iris Dataset - Classification Tree Visualization")
    print("=" * 65)

    iris = load_iris()
    X_iris, y_iris = iris.data, iris.target
    feature_names_iris = iris.feature_names
    class_names_iris = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X_iris, y_iris, test_size=0.3, random_state=42, stratify=y_iris
    )

    # Train classifiers
    clf_gini = DecisionTreeClassifier(criterion='gini', max_depth=4, random_state=42)
    clf_gini.fit(X_train, y_train)
    print(f"\n  Gini Tree - Test Accuracy: "
          f"{accuracy_score(y_test, clf_gini.predict(X_test)):.4f}")

    clf_entropy = DecisionTreeClassifier(
        criterion='entropy', max_depth=4, random_state=42
    )
    clf_entropy.fit(X_train, y_train)
    print(f"  Entropy Tree - Test Accuracy: "
          f"{accuracy_score(y_test, clf_entropy.predict(X_test)):.4f}")

    # 1. Matplotlib visualizations
    visualize_tree_matplotlib(
        clf_gini, feature_names_iris, class_names_iris,
        "Decision Tree (Gini, max_depth=4) - Iris",
        "viz_tree_gini_iris.png"
    )
    visualize_tree_matplotlib(
        clf_entropy, feature_names_iris, class_names_iris,
        "Decision Tree (Entropy, max_depth=4) - Iris",
        "viz_tree_entropy_iris.png"
    )

    # 2. Graphviz export
    visualize_tree_graphviz(
        clf_gini, feature_names_iris, class_names_iris,
        "tree_gini_iris.dot"
    )

    # 3. Text representation
    visualize_tree_text(clf_gini, feature_names_iris)

    # 4. Feature importance
    analyze_feature_importance(
        clf_gini, feature_names_iris,
        "Feature Importance (Iris - Gini)",
        "feature_importance_iris.png"
    )

    # 5. Decision boundary (using petal length and petal width)
    plot_decision_boundary(
        X_iris, y_iris, feature_names_iris, class_names_iris,
        f1_idx=2, f2_idx=3  # petal length, petal width
    )

    # ---- Part B: Breast Cancer Dataset (Feature Importance Deep Dive) ----
    print("\n\n" + "=" * 65)
    print("  PART B: Breast Cancer Dataset - Feature Importance Analysis")
    print("=" * 65)

    cancer = load_breast_cancer()
    X_cancer, y_cancer = cancer.data, cancer.target
    feature_names_cancer = cancer.feature_names
    class_names_cancer = cancer.target_names

    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_cancer, y_cancer, test_size=0.3, random_state=42, stratify=y_cancer
    )

    # Full tree
    clf_cancer = DecisionTreeClassifier(random_state=42)
    clf_cancer.fit(X_train_c, y_train_c)
    print(f"\n  Full Tree - Test Accuracy: "
          f"{accuracy_score(y_test_c, clf_cancer.predict(X_test_c)):.4f}")

    # Feature importance for cancer dataset
    analyze_feature_importance(
        clf_cancer, feature_names_cancer,
        "Feature Importance (Breast Cancer - Full Tree)",
        "feature_importance_cancer.png"
    )

    # Compare across configurations
    compare_feature_importance(X_train_c, y_train_c, feature_names_cancer)

    print(f"\n{'=' * 65}")
    print("ALL VISUALIZATIONS COMPLETE")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
