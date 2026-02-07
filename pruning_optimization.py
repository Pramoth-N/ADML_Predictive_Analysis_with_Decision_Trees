"""
=============================================================================
MODEL OPTIMIZATION: Pre-Pruning and Post-Pruning
=============================================================================
This module demonstrates pruning techniques to prevent overfitting in
decision trees.

Pre-Pruning Methods:
    - max_depth         : Limits the depth of the tree.
    - min_samples_split : Minimum samples required to split a node.
    - min_samples_leaf  : Minimum samples required in a leaf node.
    - max_leaf_nodes    : Maximum number of leaf nodes.

Post-Pruning Method:
    - Cost Complexity Pruning (ccp_alpha): Prunes branches after
      building the full tree using the effective alpha parameter.

Dataset: Breast Cancer Wisconsin (built-in scikit-learn dataset)
    - 569 samples, 30 features, 2 classes (malignant, benign)
=============================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "pruning")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load the Breast Cancer dataset."""
    data = load_breast_cancer()
    X, y = data.data, data.target
    feature_names = data.feature_names
    class_names = data.target_names

    print("=" * 65)
    print("DATASET OVERVIEW: Breast Cancer Wisconsin")
    print("=" * 65)
    print(f"  Total samples       : {X.shape[0]}")
    print(f"  Number of features  : {X.shape[1]}")
    print(f"  Classes             : {list(class_names)}")
    print(f"  Class distribution  : {dict(zip(*np.unique(y, return_counts=True)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"  Training samples    : {X_train.shape[0]}")
    print(f"  Testing samples     : {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test, feature_names, class_names


# =========================================================================
# 1. UNPRUNED (BASELINE) TREE
# =========================================================================
def train_unpruned(X_train, X_test, y_train, y_test, class_names):
    """Train a full, unpruned decision tree as baseline."""
    print(f"\n{'=' * 65}")
    print("1. BASELINE: Unpruned Decision Tree")
    print(f"{'=' * 65}")

    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, clf.predict(X_train))
    test_acc = accuracy_score(y_test, clf.predict(X_test))

    print(f"\n  Training Accuracy : {train_acc:.4f}")
    print(f"  Testing Accuracy  : {test_acc:.4f}")
    print(f"  Overfit Gap       : {train_acc - test_acc:.4f}")
    print(f"  Tree Depth        : {clf.get_depth()}")
    print(f"  Leaf Nodes        : {clf.get_n_leaves()}")

    return clf


# =========================================================================
# 2. PRE-PRUNING TECHNIQUES
# =========================================================================
def pre_pruning_max_depth(X_train, X_test, y_train, y_test):
    """Pre-pruning by limiting maximum tree depth."""
    print(f"\n{'=' * 65}")
    print("2a. PRE-PRUNING: max_depth")
    print(f"{'=' * 65}")

    depths = range(1, 16)
    train_accs = []
    test_accs = []

    for depth in depths:
        clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
        clf.fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, clf.predict(X_train)))
        test_accs.append(accuracy_score(y_test, clf.predict(X_test)))

    best_depth = depths[np.argmax(test_accs)]
    best_test_acc = max(test_accs)
    print(f"\n  Best max_depth     : {best_depth}")
    print(f"  Best Test Accuracy : {best_test_acc:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(depths, train_accs, 'b-o', label='Training Accuracy', markersize=5)
    ax.plot(depths, test_accs, 'r-o', label='Testing Accuracy', markersize=5)
    ax.axvline(x=best_depth, color='green', linestyle='--',
               label=f'Best Depth = {best_depth}')
    ax.set_xlabel("max_depth", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Pre-Pruning: Effect of max_depth", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "max_depth.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    return best_depth


def pre_pruning_min_samples_split(X_train, X_test, y_train, y_test):
    """Pre-pruning by setting minimum samples to split a node."""
    print(f"\n{'=' * 65}")
    print("2b. PRE-PRUNING: min_samples_split")
    print(f"{'=' * 65}")

    splits = range(2, 51, 2)
    train_accs = []
    test_accs = []

    for min_split in splits:
        clf = DecisionTreeClassifier(min_samples_split=min_split, random_state=42)
        clf.fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, clf.predict(X_train)))
        test_accs.append(accuracy_score(y_test, clf.predict(X_test)))

    best_split = list(splits)[np.argmax(test_accs)]
    best_test_acc = max(test_accs)
    print(f"\n  Best min_samples_split : {best_split}")
    print(f"  Best Test Accuracy     : {best_test_acc:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(splits, train_accs, 'b-o', label='Training Accuracy', markersize=4)
    ax.plot(splits, test_accs, 'r-o', label='Testing Accuracy', markersize=4)
    ax.axvline(x=best_split, color='green', linestyle='--',
               label=f'Best min_samples_split = {best_split}')
    ax.set_xlabel("min_samples_split", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Pre-Pruning: Effect of min_samples_split", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "min_samples_split.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    return best_split


def pre_pruning_min_samples_leaf(X_train, X_test, y_train, y_test):
    """Pre-pruning by setting minimum samples in a leaf node."""
    print(f"\n{'=' * 65}")
    print("2c. PRE-PRUNING: min_samples_leaf")
    print(f"{'=' * 65}")

    leaves = range(1, 26)
    train_accs = []
    test_accs = []

    for min_leaf in leaves:
        clf = DecisionTreeClassifier(min_samples_leaf=min_leaf, random_state=42)
        clf.fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, clf.predict(X_train)))
        test_accs.append(accuracy_score(y_test, clf.predict(X_test)))

    best_leaf = list(leaves)[np.argmax(test_accs)]
    best_test_acc = max(test_accs)
    print(f"\n  Best min_samples_leaf : {best_leaf}")
    print(f"  Best Test Accuracy    : {best_test_acc:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(leaves, train_accs, 'b-o', label='Training Accuracy', markersize=5)
    ax.plot(leaves, test_accs, 'r-o', label='Testing Accuracy', markersize=5)
    ax.axvline(x=best_leaf, color='green', linestyle='--',
               label=f'Best min_samples_leaf = {best_leaf}')
    ax.set_xlabel("min_samples_leaf", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Pre-Pruning: Effect of min_samples_leaf", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "min_samples_leaf.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    return best_leaf


def pre_pruning_max_leaf_nodes(X_train, X_test, y_train, y_test):
    """Pre-pruning by limiting the number of leaf nodes."""
    print(f"\n{'=' * 65}")
    print("2d. PRE-PRUNING: max_leaf_nodes")
    print(f"{'=' * 65}")

    leaf_nodes = range(2, 51)
    train_accs = []
    test_accs = []

    for max_nodes in leaf_nodes:
        clf = DecisionTreeClassifier(max_leaf_nodes=max_nodes, random_state=42)
        clf.fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, clf.predict(X_train)))
        test_accs.append(accuracy_score(y_test, clf.predict(X_test)))

    best_nodes = list(leaf_nodes)[np.argmax(test_accs)]
    best_test_acc = max(test_accs)
    print(f"\n  Best max_leaf_nodes : {best_nodes}")
    print(f"  Best Test Accuracy  : {best_test_acc:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(leaf_nodes, train_accs, 'b-o', label='Training Accuracy', markersize=3)
    ax.plot(leaf_nodes, test_accs, 'r-o', label='Testing Accuracy', markersize=3)
    ax.axvline(x=best_nodes, color='green', linestyle='--',
               label=f'Best max_leaf_nodes = {best_nodes}')
    ax.set_xlabel("max_leaf_nodes", fontsize=12)
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Pre-Pruning: Effect of max_leaf_nodes", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "max_leaf_nodes.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    return best_nodes


# =========================================================================
# 3. POST-PRUNING: Cost Complexity Pruning (ccp_alpha)
# =========================================================================
def post_pruning_ccp(X_train, X_test, y_train, y_test, class_names):
    """
    Post-pruning using Cost Complexity Pruning (Minimal Cost-Complexity).

    Steps:
    1. Build the full tree.
    2. Compute the effective alpha values for each subtree.
    3. Train trees for each alpha and evaluate performance.
    4. Select optimal alpha using cross-validation.
    """
    print(f"\n{'=' * 65}")
    print("3. POST-PRUNING: Cost Complexity Pruning (ccp_alpha)")
    print(f"{'=' * 65}")

    # Step 1: Get the cost complexity pruning path
    clf_full = DecisionTreeClassifier(random_state=42)
    clf_full.fit(X_train, y_train)

    path = clf_full.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = path.ccp_alphas
    impurities = path.impurities

    print(f"\n  Number of alpha values : {len(ccp_alphas)}")
    print(f"  Alpha range           : [{ccp_alphas.min():.6f}, {ccp_alphas.max():.6f}]")

    # Step 2: Train trees for each alpha value
    train_accs = []
    test_accs = []
    tree_depths = []
    leaf_counts = []

    for alpha in ccp_alphas:
        clf = DecisionTreeClassifier(ccp_alpha=alpha, random_state=42)
        clf.fit(X_train, y_train)
        train_accs.append(accuracy_score(y_train, clf.predict(X_train)))
        test_accs.append(accuracy_score(y_test, clf.predict(X_test)))
        tree_depths.append(clf.get_depth())
        leaf_counts.append(clf.get_n_leaves())

    train_accs = np.array(train_accs)
    test_accs = np.array(test_accs)

    # Step 3: Find optimal alpha
    best_idx = np.argmax(test_accs)
    best_alpha = ccp_alphas[best_idx]
    best_test_acc = test_accs[best_idx]

    print(f"\n  Optimal ccp_alpha     : {best_alpha:.6f}")
    print(f"  Best Test Accuracy    : {best_test_acc:.4f}")
    print(f"  Tree Depth at optimal : {tree_depths[best_idx]}")
    print(f"  Leaf Nodes at optimal : {leaf_counts[best_idx]}")

    # Step 4: Cross-validation for robust alpha selection
    print(f"\n  --- Cross-Validation for Alpha Selection ---")
    cv_scores = []
    for alpha in ccp_alphas:
        clf = DecisionTreeClassifier(ccp_alpha=alpha, random_state=42)
        scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='accuracy')
        cv_scores.append(scores.mean())

    cv_scores = np.array(cv_scores)
    best_cv_idx = np.argmax(cv_scores)
    best_cv_alpha = ccp_alphas[best_cv_idx]
    print(f"  Best CV Alpha         : {best_cv_alpha:.6f}")
    print(f"  Best CV Accuracy      : {cv_scores[best_cv_idx]:.4f}")

    # Step 5: Train the final optimized model
    clf_optimized = DecisionTreeClassifier(ccp_alpha=best_cv_alpha, random_state=42)
    clf_optimized.fit(X_train, y_train)
    final_test_acc = accuracy_score(y_test, clf_optimized.predict(X_test))

    print(f"\n  --- Final Optimized Model (ccp_alpha={best_cv_alpha:.6f}) ---")
    print(f"  Test Accuracy : {final_test_acc:.4f}")
    print(f"  Tree Depth    : {clf_optimized.get_depth()}")
    print(f"  Leaf Nodes    : {clf_optimized.get_n_leaves()}")
    print(f"\n  Classification Report:")
    print(classification_report(
        y_test, clf_optimized.predict(X_test),
        target_names=class_names, digits=4
    ))

    # ---- Plots ----
    # Plot 1: Accuracy vs alpha
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    axes[0].plot(ccp_alphas, train_accs, 'b-', label='Training Accuracy', linewidth=2)
    axes[0].plot(ccp_alphas, test_accs, 'r-', label='Testing Accuracy', linewidth=2)
    axes[0].plot(ccp_alphas, cv_scores, 'g--', label='CV Accuracy', linewidth=2)
    axes[0].axvline(x=best_cv_alpha, color='purple', linestyle=':',
                    label=f'Optimal alpha = {best_cv_alpha:.4f}')
    axes[0].set_xlabel("ccp_alpha", fontsize=12)
    axes[0].set_ylabel("Accuracy", fontsize=12)
    axes[0].set_title("Post-Pruning: Accuracy vs ccp_alpha", fontsize=14)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Impurity vs effective alpha
    axes[1].plot(ccp_alphas, impurities, 'b-o', markersize=3)
    axes[1].set_xlabel("ccp_alpha", fontsize=12)
    axes[1].set_ylabel("Total Impurity of Leaves", fontsize=12)
    axes[1].set_title("Total Impurity vs ccp_alpha", fontsize=14)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "ccp_alpha.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    # Plot 3: Tree depth and leaf count vs alpha
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(ccp_alphas, tree_depths, 'b-o', markersize=3)
    axes[0].axvline(x=best_cv_alpha, color='red', linestyle='--')
    axes[0].set_xlabel("ccp_alpha", fontsize=12)
    axes[0].set_ylabel("Tree Depth", fontsize=12)
    axes[0].set_title("Tree Depth vs ccp_alpha", fontsize=14)
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(ccp_alphas, leaf_counts, 'r-o', markersize=3)
    axes[1].axvline(x=best_cv_alpha, color='blue', linestyle='--')
    axes[1].set_xlabel("ccp_alpha", fontsize=12)
    axes[1].set_ylabel("Number of Leaf Nodes", fontsize=12)
    axes[1].set_title("Leaf Nodes vs ccp_alpha", fontsize=14)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "tree_complexity.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    return clf_optimized, best_cv_alpha


# =========================================================================
# 4. COMPARISON: All Pruning Strategies
# =========================================================================
def compare_all_strategies(
    X_train, X_test, y_train, y_test, class_names,
    best_depth, best_split, best_leaf, best_nodes, best_ccp_alpha
):
    """Compare all pruning strategies against the unpruned baseline."""
    print(f"\n{'=' * 65}")
    print("4. COMPARISON: All Pruning Strategies")
    print(f"{'=' * 65}")

    strategies = {
        "Unpruned (Baseline)": DecisionTreeClassifier(random_state=42),
        f"max_depth={best_depth}": DecisionTreeClassifier(
            max_depth=best_depth, random_state=42),
        f"min_samples_split={best_split}": DecisionTreeClassifier(
            min_samples_split=best_split, random_state=42),
        f"min_samples_leaf={best_leaf}": DecisionTreeClassifier(
            min_samples_leaf=best_leaf, random_state=42),
        f"max_leaf_nodes={best_nodes}": DecisionTreeClassifier(
            max_leaf_nodes=best_nodes, random_state=42),
        f"ccp_alpha={best_ccp_alpha:.4f}": DecisionTreeClassifier(
            ccp_alpha=best_ccp_alpha, random_state=42),
    }

    print(f"\n  {'Strategy':<30} {'Train Acc':>10} {'Test Acc':>10} "
          f"{'Depth':>6} {'Leaves':>7} {'Overfit':>8}")
    print(f"  {'-' * 71}")

    results = {}
    for name, clf in strategies.items():
        clf.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        test_acc = accuracy_score(y_test, clf.predict(X_test))
        depth = clf.get_depth()
        leaves = clf.get_n_leaves()
        overfit = train_acc - test_acc
        print(f"  {name:<30} {train_acc:>10.4f} {test_acc:>10.4f} "
              f"{depth:>6} {leaves:>7} {overfit:>8.4f}")
        results[name] = {
            'train_acc': train_acc, 'test_acc': test_acc,
            'depth': depth, 'leaves': leaves
        }

    # Bar chart comparison
    names = list(results.keys())
    train_accs = [r['train_acc'] for r in results.values()]
    test_accs = [r['test_acc'] for r in results.values()]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    bars1 = ax.bar(x - width / 2, train_accs, width, label='Training', color='steelblue')
    bars2 = ax.bar(x + width / 2, test_accs, width, label='Testing', color='coral')
    ax.set_ylabel("Accuracy", fontsize=12)
    ax.set_title("Comparison of Pruning Strategies", fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=9)
    ax.legend(fontsize=11)
    ax.set_ylim(0.85, 1.01)
    ax.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.002,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.002,
                f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=8)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "strategy_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\n  Saved: {save_path}")


def main():
    """Main function to run the complete pruning optimization pipeline."""
    # Load data
    X_train, X_test, y_train, y_test, feature_names, class_names = load_data()

    # 1. Baseline (unpruned)
    clf_unpruned = train_unpruned(X_train, X_test, y_train, y_test, class_names)

    # 2. Pre-pruning techniques
    best_depth = pre_pruning_max_depth(X_train, X_test, y_train, y_test)
    best_split = pre_pruning_min_samples_split(X_train, X_test, y_train, y_test)
    best_leaf = pre_pruning_min_samples_leaf(X_train, X_test, y_train, y_test)
    best_nodes = pre_pruning_max_leaf_nodes(X_train, X_test, y_train, y_test)

    # 3. Post-pruning (cost complexity)
    clf_optimized, best_ccp_alpha = post_pruning_ccp(
        X_train, X_test, y_train, y_test, class_names
    )

    # 4. Compare all strategies
    compare_all_strategies(
        X_train, X_test, y_train, y_test, class_names,
        best_depth, best_split, best_leaf, best_nodes, best_ccp_alpha
    )

    # 5. Visualize the optimized (post-pruned) tree
    print(f"\n{'=' * 65}")
    print("OPTIMIZED TREE VISUALIZATION (Post-Pruned)")
    print(f"{'=' * 65}")
    fig, ax = plt.subplots(figsize=(20, 10))
    plot_tree(
        clf_optimized,
        feature_names=feature_names,
        class_names=list(class_names),
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax,
    )
    ax.set_title(
        f"Post-Pruned Decision Tree (ccp_alpha={best_ccp_alpha:.4f})",
        fontsize=16,
    )
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "optimized_tree.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    return clf_optimized


if __name__ == "__main__":
    main()
