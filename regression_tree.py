"""
=============================================================================
DECISION TREE REGRESSION
=============================================================================
This module implements decision tree regressors using scikit-learn.
The splitting criterion used is Mean Squared Error (MSE).

Dataset: California Housing Dataset (built-in scikit-learn dataset)
    - 20,640 samples, 8 features
    - Target: Median house value (in $100,000s)
    - Features: MedInc, HouseAge, AveRooms, AveBedrms, Population,
                AveOccup, Latitude, Longitude
=============================================================================
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "regression")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_prepare_data():
    """Load the California Housing dataset and split into train/test sets."""
    housing = fetch_california_housing()
    X, y = housing.data, housing.target
    feature_names = housing.feature_names

    print("=" * 65)
    print("DATASET OVERVIEW: California Housing")
    print("=" * 65)
    print(f"  Total samples       : {X.shape[0]}")
    print(f"  Number of features  : {X.shape[1]}")
    print(f"  Feature names       : {feature_names}")
    print(f"  Target range        : [{y.min():.3f}, {y.max():.3f}]")
    print(f"  Target mean         : {y.mean():.3f}")
    print(f"  Target std          : {y.std():.3f}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n  Training samples    : {X_train.shape[0]}")
    print(f"  Testing samples     : {X_test.shape[0]}")

    return X_train, X_test, y_train, y_test, feature_names


def train_and_evaluate(X_train, X_test, y_train, y_test, max_depth=None, label="Full"):
    """
    Train a decision tree regressor and evaluate its performance.

    Parameters
    ----------
    max_depth : int or None
        Maximum depth of the tree. None for unlimited.
    label : str
        Label for display purposes.

    Returns
    -------
    DecisionTreeRegressor
        The trained regressor.
    """
    print(f"\n{'=' * 65}")
    print(f"DECISION TREE REGRESSOR - {label} (max_depth={max_depth})")
    print(f"{'=' * 65}")

    # Build the regressor
    reg = DecisionTreeRegressor(
        criterion='squared_error',
        max_depth=max_depth,
        random_state=42,
    )
    reg.fit(X_train, y_train)

    # Predictions
    y_train_pred = reg.predict(X_train)
    y_test_pred = reg.predict(X_test)

    # Training metrics
    print(f"\n  --- Training Metrics ---")
    print(f"  MSE  : {mean_squared_error(y_train, y_train_pred):.4f}")
    print(f"  RMSE : {np.sqrt(mean_squared_error(y_train, y_train_pred)):.4f}")
    print(f"  MAE  : {mean_absolute_error(y_train, y_train_pred):.4f}")
    print(f"  R²   : {r2_score(y_train, y_train_pred):.4f}")

    # Testing metrics
    print(f"\n  --- Testing Metrics ---")
    mse = mean_squared_error(y_test, y_test_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_test_pred)
    r2 = r2_score(y_test, y_test_pred)
    print(f"  MSE  : {mse:.4f}")
    print(f"  RMSE : {rmse:.4f}")
    print(f"  MAE  : {mae:.4f}")
    print(f"  R²   : {r2:.4f}")

    # Tree properties
    print(f"\n  --- Tree Properties ---")
    print(f"  Tree Depth : {reg.get_depth()}")
    print(f"  Leaf Nodes : {reg.get_n_leaves()}")

    # Cross-validation
    cv_scores = cross_val_score(
        reg, X_train, y_train, cv=5, scoring='neg_mean_squared_error'
    )
    cv_rmse = np.sqrt(-cv_scores)
    print(f"\n  --- 5-Fold Cross-Validation (RMSE) ---")
    print(f"  Mean : {cv_rmse.mean():.4f}")
    print(f"  Std  : {cv_rmse.std():.4f}")

    return reg


def plot_actual_vs_predicted(regressors, X_test, y_test):
    """Plot actual vs predicted values for different tree configurations."""
    n = len(regressors)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
    if n == 1:
        axes = [axes]

    for ax, (label, reg) in zip(axes, regressors.items()):
        y_pred = reg.predict(X_test)
        r2 = r2_score(y_test, y_pred)

        ax.scatter(y_test, y_pred, alpha=0.3, s=10, color='steelblue')
        ax.plot(
            [y_test.min(), y_test.max()],
            [y_test.min(), y_test.max()],
            'r--', linewidth=2, label='Perfect Prediction'
        )
        ax.set_xlabel("Actual Values", fontsize=12)
        ax.set_ylabel("Predicted Values", fontsize=12)
        ax.set_title(f"{label}\nR² = {r2:.4f}", fontsize=13)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "actual_vs_predicted.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")


def plot_depth_analysis(X_train, X_test, y_train, y_test):
    """Analyze the effect of tree depth on training and testing performance."""
    print(f"\n{'=' * 65}")
    print("DEPTH ANALYSIS: Effect of max_depth on Performance")
    print(f"{'=' * 65}")

    depths = range(1, 21)
    train_rmses = []
    test_rmses = []

    for depth in depths:
        reg = DecisionTreeRegressor(max_depth=depth, random_state=42)
        reg.fit(X_train, y_train)

        train_rmse = np.sqrt(mean_squared_error(y_train, reg.predict(X_train)))
        test_rmse = np.sqrt(mean_squared_error(y_test, reg.predict(X_test)))
        train_rmses.append(train_rmse)
        test_rmses.append(test_rmse)

    # Find optimal depth
    best_depth = depths[np.argmin(test_rmses)]
    best_rmse = min(test_rmses)
    print(f"\n  Optimal max_depth  : {best_depth}")
    print(f"  Best Test RMSE     : {best_rmse:.4f}")

    # Plot
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(depths, train_rmses, 'b-o', label='Training RMSE', markersize=5)
    ax.plot(depths, test_rmses, 'r-o', label='Testing RMSE', markersize=5)
    ax.axvline(x=best_depth, color='green', linestyle='--',
               label=f'Optimal Depth = {best_depth}')
    ax.set_xlabel("max_depth", fontsize=12)
    ax.set_ylabel("RMSE", fontsize=12)
    ax.set_title("Decision Tree Regressor: Effect of max_depth on RMSE", fontsize=14)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "depth_analysis.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    return best_depth


def main():
    """Main function to run the regression decision tree pipeline."""
    # Step 1: Load and prepare data
    X_train, X_test, y_train, y_test, feature_names = load_and_prepare_data()

    # Step 2: Train a full (unpruned) tree
    reg_full = train_and_evaluate(
        X_train, X_test, y_train, y_test, max_depth=None, label="Full (Unpruned)"
    )

    # Step 3: Depth analysis to find optimal depth
    best_depth = plot_depth_analysis(X_train, X_test, y_train, y_test)

    # Step 4: Train a depth-limited tree
    reg_pruned = train_and_evaluate(
        X_train, X_test, y_train, y_test,
        max_depth=best_depth, label="Depth-Limited"
    )

    # Step 5: Actual vs Predicted plots
    regressors = {
        "Full (Unpruned)": reg_full,
        f"Depth-Limited (depth={best_depth})": reg_pruned,
    }
    plot_actual_vs_predicted(regressors, X_test, y_test)

    # Step 6: Visualize the depth-limited tree
    print(f"\n{'=' * 65}")
    print(f"DECISION TREE VISUALIZATION (max_depth={best_depth})")
    print(f"{'=' * 65}")
    fig, ax = plt.subplots(figsize=(24, 12))
    plot_tree(
        reg_pruned,
        feature_names=feature_names,
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title(
        f"Decision Tree Regressor (max_depth={best_depth}) - California Housing",
        fontsize=16,
    )
    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, "tree_visualization.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"  Saved: {save_path}")

    return reg_full, reg_pruned


if __name__ == "__main__":
    main()
