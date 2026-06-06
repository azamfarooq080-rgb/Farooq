import matplotlib
matplotlib.use('Agg')  # Headless mode for Matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

def plot_diagnosis_distribution(df):
    """
    Plots the count of Malignant vs Benign cases.
    Demonstrates Pandas grouping/aggregating.
    """
    counts = df["diagnosis"].value_counts().reset_index()
    counts.columns = ["Diagnosis", "Count"]
    counts["Diagnosis"] = counts["Diagnosis"].map({"M": "Malignant", "B": "Benign"})
    
    fig = px.bar(
        counts, 
        x="Diagnosis", 
        y="Count",
        color="Diagnosis",
        color_discrete_map={"Malignant": "#D62728", "Benign": "#1F77B4"},
        text="Count",
        title="Diagnosis Distribution (Malignant vs Benign)"
    )
    fig.update_layout(
        template="plotly_dark",
        xaxis_title="Diagnosis",
        yaxis_title="Number of Samples",
        showlegend=False
    )
    return fig

def plot_feature_distribution(df, feature_name, plot_type="Violin"):
    """
    Plots the distribution of a single feature split by diagnosis.
    Demonstrates Matplotlib and Seaborn plotting.
    """
    fig, ax = plt.subplots(figsize=(8, 5))
    
    # Set styling
    sns.set_theme(style="darkgrid")
    plt.rcParams.update({
        'figure.facecolor': '#1E1E1E',
        'axes.facecolor': '#252526',
        'text.color': 'white',
        'axes.labelcolor': 'white',
        'xtick.color': 'white',
        'ytick.color': 'white',
        'grid.color': '#3C3C3C'
    })
    
    df_plot = df.copy()
    df_plot["Diagnosis"] = df_plot["diagnosis"].map({"M": "Malignant", "B": "Benign"})
    
    palette = {"Malignant": "#FF5252", "Benign": "#448AFF"}
    
    if plot_type == "Violin":
        sns.violinplot(
            data=df_plot, 
            x="Diagnosis", 
            y=feature_name, 
            hue="Diagnosis",
            palette=palette, 
            inner="quart", 
            ax=ax,
            legend=False
        )
    elif plot_type == "Box":
        sns.boxplot(
            data=df_plot, 
            x="Diagnosis", 
            y=feature_name, 
            hue="Diagnosis",
            palette=palette, 
            ax=ax,
            legend=False
        )
    else:
        sns.histplot(
            data=df_plot, 
            x=feature_name, 
            hue="Diagnosis", 
            palette=palette, 
            kde=True, 
            multiple="stack", 
            ax=ax
        )
        
    ax.set_title(f"Distribution of {feature_name} by Diagnosis", color='white', fontsize=14, pad=15)
    ax.set_xlabel("Diagnosis", color='white', labelpad=10)
    ax.set_ylabel(feature_name, color='white', labelpad=10)
    
    plt.tight_layout()
    return fig

def plot_correlation_heatmap(df, selected_features):
    """
    Plots a correlation heatmap for a subset of features.
    Demonstrates Pandas reshaping and correlation computation.
    """
    if len(selected_features) < 2:
        # Return an empty plotly figure
        return go.Figure()
        
    # Subsetting and calculating correlation matrix
    corr_matrix = df[selected_features].corr()
    
    # We can also demonstrate melt / pivot here to reshape
    # e.g., melting the correlation matrix for a custom plot if needed,
    # but plotly express can plot the correlation matrix directly.
    fig = px.imshow(
        corr_matrix,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdBu_r",
        range_color=[-1, 1],
        title="Feature Correlation Matrix"
    )
    
    fig.update_layout(
        template="plotly_dark",
        width=700,
        height=600,
        coloraxis_colorbar=dict(title="Correlation")
    )
    return fig

def plot_feature_comparison(df, x_feature, y_feature):
    """
    Plots an interactive scatter plot of two features.
    """
    df_plot = df.copy()
    df_plot["Diagnosis"] = df_plot["diagnosis"].map({"M": "Malignant", "B": "Benign"})
    
    fig = px.scatter(
        df_plot,
        x=x_feature,
        y=y_feature,
        color="Diagnosis",
        color_discrete_map={"Malignant": "#D62728", "Benign": "#1F77B4"},
        hover_data=["id"],
        title=f"{y_feature} vs {x_feature}"
    )
    
    fig.update_layout(
        template="plotly_dark",
        xaxis_title=x_feature,
        yaxis_title=y_feature
    )
    return fig

def run_numpy_pca(df, feature_cols, n_components=2):
    """
    Performs PCA using pure NumPy operations.
    Demonstrates:
    - Array Creation (NumPy-01)
    - Basic Operations (NumPy-03)
    - Indexing and Slicing (NumPy-04)
    - Broadcasting and Reshaping (NumPy-05)
    - Array Manipulation (NumPy-06)
    """
    # 1. Extract feature matrix X (NumPy array creation from Pandas)
    X = df[feature_cols].to_numpy()
    
    # 2. Mean centering using broadcasting subtraction
    # shape of X is (569, 30), shape of X.mean(axis=0) is (30,)
    # Subtraction broadcasts (569, 30) - (30,) -> centering each column
    mean_vec = X.mean(axis=0)
    X_centered = X - mean_vec
    
    # 3. Standardization (divide by standard deviation to scale features)
    std_vec = X_centered.std(axis=0)
    # Avoid division by zero
    std_vec[std_vec == 0] = 1.0
    X_scaled = X_centered / std_vec
    
    # 4. Covariance matrix calculation
    # cov = (X_scaled^T * X_scaled) / (N - 1)
    # Using transpose and matrix multiplication
    N = X_scaled.shape[0]
    cov_matrix = np.dot(X_scaled.T, X_scaled) / (N - 1)
    
    # 5. Eigenvalue and Eigenvector decomposition
    # eigh is for symmetric/Hermitian matrices (covariance matrix is symmetric)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # 6. Sort eigenvalues and eigenvectors in descending order
    # eigenvalues/eigenvectors from eigh are sorted in ascending order.
    # We slice and reverse using NumPy slicing [::-1]
    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[sorted_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    
    # 7. Select top n_components
    selected_vectors = sorted_eigenvectors[:, :n_components]
    
    # 8. Project the data: X_pca = X_scaled * selected_vectors
    X_pca = np.dot(X_scaled, selected_vectors)
    
    # 9. Calculate explained variance ratio
    total_variance = np.sum(sorted_eigenvalues)
    explained_variance_ratio = sorted_eigenvalues[:n_components] / total_variance
    
    return X_pca, explained_variance_ratio

def plot_pca_projection(df, feature_cols):
    """
    Performs custom NumPy PCA and plots the 2D projection.
    """
    if df.empty or len(feature_cols) < 2:
        return go.Figure()
        
    # Run the NumPy PCA
    X_pca, explained_var = run_numpy_pca(df, feature_cols, n_components=2)
    
    # Construct a new dataframe for plotting
    pca_df = pd.DataFrame(data=X_pca, columns=["PC1", "PC2"])
    pca_df["Diagnosis"] = df["diagnosis"].reset_index(drop=True).map({"M": "Malignant", "B": "Benign"})
    pca_df["id"] = df["id"].reset_index(drop=True)
    
    # Format variance percentage
    pc1_var = explained_var[0] * 100
    pc2_var = explained_var[1] * 100
    
    fig = px.scatter(
        pca_df,
        x="PC1",
        y="PC2",
        color="Diagnosis",
        color_discrete_map={"Malignant": "#D62728", "Benign": "#1F77B4"},
        hover_data=["id"],
        title=f"2D PCA Projection (Explained Variance: PC1={pc1_var:.1f}%, PC2={pc2_var:.1f}%)"
    )
    
    fig.update_layout(
        template="plotly_dark",
        xaxis_title=f"PC1 ({pc1_var:.1f}%)",
        yaxis_title=f"PC2 ({pc2_var:.1f}%)"
    )
    return fig

def plot_diagnosis_crosstab(df, feature_name):
    """
    Creates a crosstab visualization.
    Demonstrates pd.crosstab and Reshape using pivot, melt, crosstab (Pandas-11).
    """
    # Create bin categories for the feature using pandas cut
    df_bins = df.copy()
    # Use 5 equal-width bins for the feature
    df_bins["Feature Bin"] = pd.cut(df_bins[feature_name], bins=5)
    
    # Create crosstab
    ct = pd.crosstab(df_bins["Feature Bin"], df_bins["diagnosis"])
    ct.columns = ["Benign", "Malignant"]
    ct = ct.reset_index()
    
    # Convert bin interval to string for plotting
    ct["Feature Bin"] = ct["Feature Bin"].astype(str)
    
    # Melt dataframe for plotting in plotly (crosstab to long format)
    # Demonstrates reshaping
    ct_melted = ct.melt(id_vars="Feature Bin", value_vars=["Benign", "Malignant"], 
                        var_name="Diagnosis", value_name="Count")
    
    fig = px.bar(
        ct_melted,
        x="Feature Bin",
        y="Count",
        color="Diagnosis",
        barmode="group",
        color_discrete_map={"Malignant": "#D62728", "Benign": "#1F77B4"},
        title=f"Binned {feature_name} by Diagnosis (Crosstab)"
    )
    fig.update_layout(
        template="plotly_dark",
        xaxis_title=f"{feature_name} (Binned)",
        yaxis_title="Count"
    )
    return fig
