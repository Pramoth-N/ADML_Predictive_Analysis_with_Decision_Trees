"""
=============================================================================
DECISION TREE CONSTRUCTION REPORT
=============================================================================
Predictive Analysis with Decision Trees
-----------------------------------------

1. WHAT IS A DECISION TREE?
============================
A Decision Tree is a supervised machine learning algorithm used for both
classification and regression tasks. It works by recursively splitting the
dataset into subsets based on feature values, creating a tree-like structure
of decisions.

Structure:
- Root Node    : The topmost node representing the entire dataset.
- Internal Node: A node that splits data based on a feature condition.
- Branch       : The outcome of a split (e.g., Yes/No, <=threshold/>threshold).
- Leaf Node    : A terminal node that holds the final prediction.

How It Works:
    1. Select the best feature to split the data.
    2. Create branches for each possible outcome of the split.
    3. Recursively repeat for each branch until a stopping criterion is met.
    4. Assign a class label (classification) or value (regression) to each leaf.


2. SPLITTING CRITERIA
======================

2.1 Entropy and Information Gain (Used in ID3, C4.5)
------------------------------------------------------
Entropy measures the impurity or disorder in a dataset.

    Entropy(S) = - sum( p_i * log2(p_i) )  for each class i

Where p_i is the proportion of samples belonging to class i.

- Entropy = 0   : All samples belong to one class (pure node).
- Entropy = 1   : Samples are equally split between classes (maximum impurity).

Information Gain measures the reduction in entropy after a split:

    IG(S, A) = Entropy(S) - sum( (|S_v| / |S|) * Entropy(S_v) )

Where A is the feature, and S_v is the subset of S for value v of A.
The feature with the HIGHEST information gain is chosen for the split.


2.2 Gini Index (Used in CART)
------------------------------
Gini Index measures the probability of misclassifying a randomly chosen
sample if it were labeled according to the distribution in the node.

    Gini(S) = 1 - sum( p_i^2 )  for each class i

- Gini = 0   : Pure node (all samples belong to one class).
- Gini = 0.5 : Maximum impurity for binary classification.

For a split on feature A:
    Gini_split(S, A) = sum( (|S_v| / |S|) * Gini(S_v) )

The feature with the LOWEST Gini index is chosen for the split.


2.3 Entropy vs Gini Index Comparison
--------------------------------------
+----------------+---------------------------+---------------------------+
|   Property     |       Entropy             |       Gini Index          |
+----------------+---------------------------+---------------------------+
| Range          | [0, log2(K)] for K classes| [0, 1 - 1/K]             |
| Computation    | Uses logarithm (slower)   | Uses squares (faster)    |
| Preference     | Favors balanced splits    | Favors pure splits       |
| Used in        | ID3, C4.5 algorithms      | CART algorithm            |
| In practice    | Similar performance to Gini| Default in scikit-learn  |
+----------------+---------------------------+---------------------------+


3. PRUNING TECHNIQUES
======================
Decision trees are prone to overfitting, especially when they grow too deep.
Pruning helps control tree complexity and improve generalization.

3.1 Pre-Pruning (Early Stopping)
----------------------------------
Stop the tree from growing before it fully fits the training data.

Methods:
- max_depth       : Limit the maximum depth of the tree.
- min_samples_split: Minimum number of samples required to split a node.
- min_samples_leaf : Minimum number of samples required in a leaf node.
- max_leaf_nodes  : Maximum number of leaf nodes allowed.
- max_features    : Maximum number of features considered for splitting.

Pros: Computationally efficient, prevents overfitting early.
Cons: Risk of underfitting if constraints are too strict.

3.2 Post-Pruning (Cost Complexity Pruning / Minimal Cost-Complexity)
----------------------------------------------------------------------
Grow the full tree first, then remove branches that contribute little
to overall performance.

The cost-complexity measure for a subtree T is:
    R_alpha(T) = R(T) + alpha * |T|

Where:
- R(T)   : Misclassification rate (or impurity) of tree T.
- |T|    : Number of leaf nodes in tree T.
- alpha  : Complexity parameter (higher alpha = more pruning).

Process:
1. Build the full decision tree.
2. Compute the effective alpha for each internal node.
3. For increasing values of alpha, prune subtrees with lowest effective alpha.
4. Use cross-validation to select the optimal alpha.

Pros: More accurate than pre-pruning (considers full tree structure).
Cons: Computationally more expensive (builds full tree first).


4. DECISION TREES FOR REGRESSION
==================================
For regression tasks, the splitting criterion changes:

- Mean Squared Error (MSE): Minimizes variance within each node.
    MSE = (1/n) * sum( (y_i - y_mean)^2 )

- The prediction at each leaf is the mean of target values.
- Pruning techniques apply similarly to classification trees.


5. ADVANTAGES AND LIMITATIONS
===============================

Advantages:
- Easy to understand and interpret (white-box model).
- Requires little data preprocessing (no normalization needed).
- Handles both numerical and categorical data.
- Captures non-linear relationships.
- Feature importance is built-in.

Limitations:
- Prone to overfitting (mitigated by pruning).
- Sensitive to small data changes (high variance).
- Biased toward features with more levels.
- Cannot extrapolate beyond training data range (regression).
- Greedy algorithm - may not find globally optimal tree.

=============================================================================
"""

import numpy as np


def calculate_entropy(y):
    """
    Calculate the entropy of a label array.

    Entropy(S) = -sum(p_i * log2(p_i)) for each class i

    Parameters
    ----------
    y : array-like
        Array of class labels.

    Returns
    -------
    float
        Entropy value.
    """
    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
    return entropy


def calculate_gini(y):
    """
    Calculate the Gini index of a label array.

    Gini(S) = 1 - sum(p_i^2) for each class i

    Parameters
    ----------
    y : array-like
        Array of class labels.

    Returns
    -------
    float
        Gini index value.
    """
    classes, counts = np.unique(y, return_counts=True)
    probabilities = counts / len(y)
    gini = 1 - np.sum(probabilities ** 2)
    return gini


def calculate_information_gain(y_parent, y_children):
    """
    Calculate the information gain from a split.

    IG = Entropy(parent) - weighted sum of Entropy(children)

    Parameters
    ----------
    y_parent : array-like
        Labels of the parent node.
    y_children : list of array-like
        Labels of each child node after the split.

    Returns
    -------
    float
        Information gain value.
    """
    parent_entropy = calculate_entropy(y_parent)
    n = len(y_parent)
    weighted_child_entropy = sum(
        (len(child) / n) * calculate_entropy(child)
        for child in y_children
    )
    return parent_entropy - weighted_child_entropy


def demonstrate_entropy_and_gini():
    """Demonstrate entropy and Gini calculations with examples."""
    print("=" * 65)
    print("DEMONSTRATION: Entropy and Gini Index Calculations")
    print("=" * 65)

    # Case 1: Pure node
    pure = np.array([1, 1, 1, 1, 1])
    print(f"\nCase 1 - Pure node {pure}")
    print(f"  Entropy : {calculate_entropy(pure):.4f}  (Expected: 0.0)")
    print(f"  Gini    : {calculate_gini(pure):.4f}  (Expected: 0.0)")

    # Case 2: Maximum impurity (binary)
    impure = np.array([0, 0, 0, 1, 1, 1])
    print(f"\nCase 2 - Maximum impurity {impure}")
    print(f"  Entropy : {calculate_entropy(impure):.4f}  (Expected: 1.0)")
    print(f"  Gini    : {calculate_gini(impure):.4f}  (Expected: 0.5)")

    # Case 3: Moderate impurity
    moderate = np.array([0, 0, 0, 0, 1, 1])
    print(f"\nCase 3 - Moderate impurity {moderate}")
    print(f"  Entropy : {calculate_entropy(moderate):.4f}")
    print(f"  Gini    : {calculate_gini(moderate):.4f}")

    # Case 4: Information Gain
    print(f"\n{'=' * 65}")
    print("DEMONSTRATION: Information Gain")
    print(f"{'=' * 65}")
    parent = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])
    child_left = np.array([0, 0, 0, 0, 1])
    child_right = np.array([1, 1, 1, 1, 1])
    ig = calculate_information_gain(parent, [child_left, child_right])
    print(f"\nParent labels : {parent}")
    print(f"Left child    : {child_left}")
    print(f"Right child   : {child_right}")
    print(f"Parent Entropy: {calculate_entropy(parent):.4f}")
    print(f"Left Entropy  : {calculate_entropy(child_left):.4f}")
    print(f"Right Entropy : {calculate_entropy(child_right):.4f}")
    print(f"Info Gain     : {ig:.4f}")

    # Case 5: Three classes
    print(f"\n{'=' * 65}")
    print("DEMONSTRATION: Multi-class (3 classes)")
    print(f"{'=' * 65}")
    multi = np.array([0, 0, 1, 1, 2, 2])
    print(f"\nLabels  : {multi}")
    print(f"Entropy : {calculate_entropy(multi):.4f}  (Expected: ~1.585)")
    print(f"Gini    : {calculate_gini(multi):.4f}  (Expected: ~0.667)")


if __name__ == "__main__":
    demonstrate_entropy_and_gini()
