"""
Generate a PDF report containing all output images organized by section.
"""

import os
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

SECTIONS = [
    {
        "title": "1. Classification Decision Tree (Iris Dataset)",
        "folder": "classification",
        "images": [
            ("tree_gini.png", "Decision Tree - Gini Index"),
            ("tree_entropy.png", "Decision Tree - Entropy / Information Gain"),
            ("confusion_matrices.png", "Confusion Matrices: Entropy vs Gini"),
        ],
    },
    {
        "title": "2. Regression Decision Tree (California Housing Dataset)",
        "folder": "regression",
        "images": [
            ("depth_analysis.png", "Effect of max_depth on RMSE"),
            ("actual_vs_predicted.png", "Actual vs Predicted Values"),
            ("tree_visualization.png", "Depth-Limited Regression Tree"),
        ],
    },
    {
        "title": "3. Model Optimization - Pruning Techniques (Breast Cancer Dataset)",
        "folder": "pruning",
        "images": [
            ("max_depth.png", "Pre-Pruning: max_depth"),
            ("min_samples_split.png", "Pre-Pruning: min_samples_split"),
            ("min_samples_leaf.png", "Pre-Pruning: min_samples_leaf"),
            ("max_leaf_nodes.png", "Pre-Pruning: max_leaf_nodes"),
            ("ccp_alpha.png", "Post-Pruning: Cost Complexity Pruning (ccp_alpha)"),
            ("tree_complexity.png", "Tree Depth & Leaf Nodes vs ccp_alpha"),
            ("strategy_comparison.png", "Comparison of All Pruning Strategies"),
            ("optimized_tree.png", "Optimized Post-Pruned Decision Tree"),
        ],
    },
    {
        "title": "4. Visualization & Feature Importance",
        "folder": "visualization",
        "images": [
            ("viz_tree_gini_iris.png", "Decision Tree Visualization (Gini) - Iris"),
            ("viz_tree_entropy_iris.png", "Decision Tree Visualization (Entropy) - Iris"),
            ("feature_importance_iris.png", "Feature Importance - Iris Dataset"),
            ("feature_importance_cancer.png", "Feature Importance - Breast Cancer Dataset"),
            ("feature_importance_comparison.png", "Feature Importance Across Configurations"),
            ("decision_boundary.png", "Decision Boundary & Corresponding Tree"),
        ],
    },
]


def add_title_page(pdf):
    """Add a title page to the PDF."""
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.set_axis_off()
    ax.text(
        0.5, 0.65,
        "Predictive Analysis with Decision Trees",
        transform=ax.transAxes, fontsize=28, fontweight="bold",
        ha="center", va="center",
    )
    ax.text(
        0.5, 0.50,
        "Classification | Regression | Pruning | Visualization",
        transform=ax.transAxes, fontsize=16, color="gray",
        ha="center", va="center",
    )
    ax.text(
        0.5, 0.35,
        "Output Report — All Generated Figures",
        transform=ax.transAxes, fontsize=14,
        ha="center", va="center",
    )
    pdf.savefig(fig)
    plt.close(fig)


def add_section_page(pdf, title):
    """Add a section divider page."""
    fig, ax = plt.subplots(figsize=(11.69, 8.27))
    ax.set_axis_off()
    ax.text(
        0.5, 0.5, title,
        transform=ax.transAxes, fontsize=24, fontweight="bold",
        ha="center", va="center",
    )
    ax.plot([0.2, 0.8], [0.42, 0.42], color="steelblue", linewidth=2,
            transform=ax.transAxes, clip_on=False)
    pdf.savefig(fig)
    plt.close(fig)


def add_image_page(pdf, image_path, caption):
    """Add a page with a single image and caption."""
    img = mpimg.imread(image_path)
    h, w = img.shape[:2]
    aspect = w / h

    # Landscape A4
    fig_w, fig_h = 11.69, 8.27
    usable_h = fig_h - 1.0  # leave room for caption

    if aspect >= fig_w / usable_h:
        disp_w = fig_w - 0.5
        disp_h = disp_w / aspect
    else:
        disp_h = usable_h - 0.3
        disp_w = disp_h * aspect

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.set_axis_off()

    # Center the image
    left = (fig_w - disp_w) / 2 / fig_w
    bottom = (fig_h - disp_h - 0.4) / 2 / fig_h  # shift up slightly
    ax_img = fig.add_axes([left, bottom, disp_w / fig_w, disp_h / fig_h])
    ax_img.imshow(img)
    ax_img.set_axis_off()

    # Caption at top
    ax.text(
        0.5, 0.97, caption,
        transform=ax.transAxes, fontsize=14, fontweight="bold",
        ha="center", va="top",
    )

    pdf.savefig(fig)
    plt.close(fig)


def main():
    pdf_path = os.path.join(OUTPUT_DIR, "decision_tree_report.pdf")

    with PdfPages(pdf_path) as pdf:
        add_title_page(pdf)

        for section in SECTIONS:
            add_section_page(pdf, section["title"])
            folder = os.path.join(OUTPUT_DIR, section["folder"])

            for filename, caption in section["images"]:
                path = os.path.join(folder, filename)
                if os.path.exists(path):
                    add_image_page(pdf, path, caption)
                    print(f"  Added: {caption}")
                else:
                    print(f"  MISSING: {path}")

    print(f"\nPDF saved: {pdf_path}")


if __name__ == "__main__":
    main()
