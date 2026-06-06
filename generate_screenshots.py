import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Headless mode
import matplotlib.pyplot as plt
import seaborn as sns
import charts

def main():
    # Load dataset
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "wdbc.csv")
    if not os.path.exists(csv_path):
        print(f"Dataset not found at {csv_path}. Please run download_data.py first.")
        return
        
    df = pd.read_csv(csv_path)
    
    # Create screenshots directory
    screenshots_dir = os.path.join(script_dir, "screenshots")
    os.makedirs(screenshots_dir, exist_ok=True)
    print(f"Saving screenshots to {screenshots_dir}...")
    
    # Set dark-theme aesthetic for saved figures
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        'figure.facecolor': '#1E1E1E',
        'axes.facecolor': '#252526',
        'text.color': 'white',
        'axes.labelcolor': 'white',
        'xtick.color': 'white',
        'ytick.color': 'white',
        'grid.color': '#3C3C3C',
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 11
    })
    
    # --- 1. Diagnosis Distribution ---
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = df["diagnosis"].value_counts()
    bars = ax.bar(["Benign", "Malignant"], [counts["B"], counts["M"]], color=["#448AFF", "#FF5252"], width=0.6)
    # Add count labels on top of bars
    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 10, f"{yval}", ha='center', va='bottom', color='white', fontweight='bold')
    ax.set_title("Diagnosis Distribution (Malignant vs Benign)", color='white', pad=15)
    ax.set_ylabel("Number of Samples", color='white')
    plt.tight_layout()
    fig.savefig(os.path.join(screenshots_dir, "1_diagnosis_distribution.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Generated: 1_diagnosis_distribution.png")
    
    # --- 2. Feature Distribution (Violin) ---
    fig = charts.plot_feature_distribution(df, "radius_mean", "Violin")
    fig.savefig(os.path.join(screenshots_dir, "2_feature_distribution_violin.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Generated: 2_feature_distribution_violin.png")
    
    # --- 3. Feature Distribution (Box) ---
    fig = charts.plot_feature_distribution(df, "texture_mean", "Box")
    fig.savefig(os.path.join(screenshots_dir, "3_feature_distribution_box.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Generated: 3_feature_distribution_box.png")
    
    # --- 4. Feature Distribution (Histogram) ---
    fig = charts.plot_feature_distribution(df, "area_mean", "Histogram")
    fig.savefig(os.path.join(screenshots_dir, "4_feature_distribution_histogram.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Generated: 4_feature_distribution_histogram.png")
    
    # --- 5. Feature Comparison Scatter (Bivariate) ---
    fig, ax = plt.subplots(figsize=(8, 6))
    df_plot = df.copy()
    df_plot["Diagnosis"] = df_plot["diagnosis"].map({"M": "Malignant", "B": "Benign"})
    sns.scatterplot(
        data=df_plot,
        x="radius_mean",
        y="texture_mean",
        hue="Diagnosis",
        palette={"Malignant": "#FF5252", "Benign": "#448AFF"},
        alpha=0.8,
        ax=ax
    )
    ax.set_title("Texture Mean vs Radius Mean", color='white', pad=15)
    ax.set_xlabel("Radius Mean", color='white')
    ax.set_ylabel("Texture Mean", color='white')
    ax.legend(facecolor='#1E1E1E', edgecolor='#333333', labelcolor='white')
    plt.tight_layout()
    fig.savefig(os.path.join(screenshots_dir, "5_feature_comparison_scatter.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Generated: 5_feature_comparison_scatter.png")
    
    # --- 6. Correlation Heatmap ---
    fig, ax = plt.subplots(figsize=(10, 8))
    mean_cols = [c for c in df.columns if c.endswith("_mean")]
    corr_matrix = df[mean_cols].corr()
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        ax=ax,
        cbar_kws={'label': 'Correlation'}
    )
    ax.set_title("Correlation Matrix (Mean Features)", color='white', pad=15)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(os.path.join(screenshots_dir, "6_correlation_matrix.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Generated: 6_correlation_matrix.png")
    
    # --- 7. PCA Projection (NumPy-based) ---
    # Perform custom NumPy PCA
    all_features = [col for col in df.columns if col not in ["id", "diagnosis"]]
    X_pca, explained_var = charts.run_numpy_pca(df, all_features, n_components=2)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    pc1_var = explained_var[0] * 100
    pc2_var = explained_var[1] * 100
    
    df_pca = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
    df_pca["Diagnosis"] = df["diagnosis"].map({"M": "Malignant", "B": "Benign"})
    
    sns.scatterplot(
        data=df_pca,
        x="PC1",
        y="PC2",
        hue="Diagnosis",
        palette={"Malignant": "#FF5252", "Benign": "#448AFF"},
        alpha=0.8,
        ax=ax
    )
    ax.set_title(f"2D PCA Projection (Explained Variance: PC1={pc1_var:.1f}%, PC2={pc2_var:.1f}%)", color='white', pad=15)
    ax.set_xlabel(f"PC1 ({pc1_var:.1f}%)", color='white')
    ax.set_ylabel(f"PC2 ({pc2_var:.1f}%)", color='white')
    ax.legend(facecolor='#1E1E1E', edgecolor='#333333', labelcolor='white')
    plt.tight_layout()
    fig.savefig(os.path.join(screenshots_dir, "7_pca_projection.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Generated: 7_pca_projection.png")
    
    # --- 8. Crosstab Analysis (Binned vs Diagnosis) ---
    fig, ax = plt.subplots(figsize=(8, 5))
    df_bins = df.copy()
    df_bins["Feature Bin"] = pd.cut(df_bins["radius_mean"], bins=5)
    ct = pd.crosstab(df_bins["Feature Bin"], df_bins["diagnosis"])
    ct.columns = ["Benign", "Malignant"]
    
    ct.plot(kind="bar", stacked=False, color=["#448AFF", "#FF5252"], ax=ax, width=0.6)
    ax.set_title("Binned Radius Mean by Diagnosis (Crosstab)", color='white', pad=15)
    ax.set_xlabel("Radius Mean (Binned)", color='white')
    ax.set_ylabel("Count", color='white')
    ax.legend(facecolor='#1E1E1E', edgecolor='#333333', labelcolor='white')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    fig.savefig(os.path.join(screenshots_dir, "8_diagnosis_crosstab.png"), dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print("Generated: 8_diagnosis_crosstab.png")
    
    print("All screenshots generated successfully.")

if __name__ == "__main__":
    main()
