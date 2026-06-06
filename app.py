import streamlit as st
import pandas as pd
import numpy as np
import os
import filters
import charts

# Page Configuration
st.set_page_config(
    page_title="Wisconsin Breast Cancer Diagnostic Dashboard",
    page_icon="🎗️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom styling for dark-theme premium aesthetics
st.markdown("""
<style>
    .metric-card {
        background-color: #1E1E1E;
        border: 1px solid #333333;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
    }
    .metric-val-m {
        color: #FF5252;
        font-size: 24px;
        font-weight: bold;
    }
    .metric-val-b {
        color: #448AFF;
        font-size: 24px;
        font-weight: bold;
    }
    .metric-val-neutral {
        color: #E0E0E0;
        font-size: 24px;
        font-weight: bold;
    }
    .metric-label {
        font-size: 14px;
        color: #888888;
        text-transform: uppercase;
        margin-bottom: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Load dataset
@st.cache_data
def load_data():
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wdbc.csv")
    if not os.path.exists(csv_path):
        with st.spinner("Downloading Wisconsin Diagnostic Breast Cancer dataset..."):
            try:
                import download_data
                download_data.download_wdbc_dataset()
            except Exception as e:
                st.error(f"Failed to auto-download dataset: {e}. Please run download_data.py manually.")
                st.stop()
    # Pandas I/O with CSV (Pandas-04)
    df = pd.read_csv(csv_path)
    return df

# Main logic
def main():
    st.title("🎗️ Breast Cancer Wisconsin (Diagnostic) Dashboard")
    st.subheader("Interactive Analysis of Cell Nuclei Features from Fine Needle Aspirates")
    
    # Load raw data
    df_raw = load_data()
    
    # Run missing data check behind the scenes
    filters.check_missing_data(df_raw)
    
    # List of 30 features
    all_features = [col for col in df_raw.columns if col not in ["id", "diagnosis"]]
    mean_features = [f for f in all_features if f.endswith("_mean")]
    se_features = [f for f in all_features if f.endswith("_se")]
    worst_features = [f for f in all_features if f.endswith("_worst")]
    
    # Sidebar Filters
    st.sidebar.header("🛠️ Dashboard Filters")
    st.sidebar.markdown("Filter samples in the dataset below:")
    
    # 1. Diagnosis Filter
    selected_diagnoses = st.sidebar.multiselect(
        "Select Diagnosis",
        options=["B", "M"],
        default=["B", "M"],
        format_func=lambda x: "Benign" if x == "B" else "Malignant"
    )
    
    # 2. Dynamic Feature Range Sliders
    st.sidebar.subheader("Filter by Features (Mean)")
    # We display sliders for 3 key mean features to avoid sidebar clutter
    filter_features = ["radius_mean", "texture_mean", "area_mean"]
    ranges = filters.get_feature_ranges(df_raw, filter_features)
    
    range_filters = {}
    for feat in filter_features:
        min_val, max_val = ranges[feat]
        val = st.sidebar.slider(
            f"{feat.replace('_', ' ').title()}",
            min_value=float(np.floor(min_val)),
            max_value=float(np.ceil(max_val)),
            value=(float(min_val), float(max_val))
        )
        range_filters[feat] = val
        
    # Apply Filters via filters.py module
    df = filters.filter_dataframe(df_raw, selected_diagnoses, range_filters)
    
    # Calculate dataset stats (Pandas Subsetting & Modifying)
    total_samples = len(df)
    
    if total_samples > 0:
        malignant_count = len(df[df["diagnosis"] == "M"])
        benign_count = len(df[df["diagnosis"] == "B"])
        malignant_ratio = (malignant_count / total_samples) * 100
    else:
        malignant_count = benign_count = malignant_ratio = 0
        
    # Metrics display row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Total Samples</div>
            <div class="metric-val-neutral">{total_samples}</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Malignant (M)</div>
            <div class="metric-val-m">{malignant_count}</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Benign (B)</div>
            <div class="metric-val-b">{benign_count}</div>
        </div>
        """, unsafe_allow_html=True)
    with col4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Malignant Ratio</div>
            <div class="metric-val-m">{malignant_ratio:.1f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
    st.markdown("---")
    
    if df.empty:
        st.warning("⚠️ No data available with the current filter settings. Adjust the feature sliders in the sidebar.")
        return
        
    # Tabs
    tab_overview, tab_dist, tab_scatter, tab_corr, tab_pca, tab_edu = st.tabs([
        "📊 Overview", 
        "📈 Feature Distribution", 
        "🔍 Feature Relationships", 
        "🌡️ Correlation Matrix", 
        "⚡ NumPy PCA",
        "📚 NumPy/Pandas Concepts"
    ])
    
    # ------------------ Tab 1: Overview ------------------
    with tab_overview:
        st.header("Dataset Overview")
        col_bar, col_table = st.columns([3, 2])
        
        with col_bar:
            # Diagnosis Distribution Chart
            fig_dist = charts.plot_diagnosis_distribution(df)
            st.plotly_chart(fig_dist, use_container_width=True)
            
        with col_table:
            st.subheader("Diagnosis Group Averages")
            st.markdown("Summary statistics grouping by diagnosis class (Pandas Aggregating & Grouping):")
            # Grouping and Aggregating Data (Pandas-09)
            group_avg = df.groupby("diagnosis")[["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "smoothness_mean"]].mean()
            group_avg.index = group_avg.index.map({"M": "Malignant", "B": "Benign"})
            st.dataframe(group_avg.style.format("{:.3f}").background_gradient(cmap="Blues"))
            
        st.markdown("### Crosstab Analysis: Feature Binned vs. Diagnosis")
        crosstab_feat = st.selectbox("Select Feature for Crosstab Analysis:", mean_features, index=0, key="ct_feat_select")
        fig_ct = charts.plot_diagnosis_crosstab(df, crosstab_feat)
        st.plotly_chart(fig_ct, use_container_width=True)
        
    # ------------------ Tab 2: Feature Distribution ------------------
    with tab_dist:
        st.header("Feature Distribution Plotter")
        col_sel, col_plot = st.columns([1, 3])
        
        with col_sel:
            st.markdown("#### Distribution Configuration")
            selected_feat = st.selectbox("Select Feature:", all_features, index=0)
            plot_type = st.radio("Select Plot Type:", ["Violin", "Box", "Histogram"])
            
        with col_plot:
            fig_dist = charts.plot_feature_distribution(df, selected_feat, plot_type)
            st.pyplot(fig_dist)
            
    # ------------------ Tab 3: Feature Relationships ------------------
    with tab_scatter:
        st.header("Bivariate Relationship Analysis")
        col_sc_sel, col_sc_plot = st.columns([1, 3])
        
        with col_sc_sel:
            st.markdown("#### Scatter Coordinates")
            x_feat = st.selectbox("X-Axis Feature:", all_features, index=0)
            y_feat = st.selectbox("Y-Axis Feature:", all_features, index=3)  # default to area_mean
            
        with col_sc_plot:
            fig_scatter = charts.plot_feature_comparison(df, x_feat, y_feat)
            st.plotly_chart(fig_scatter, use_container_width=True)
            
    # ------------------ Tab 4: Correlation Matrix ------------------
    with tab_corr:
        st.header("Feature Correlations")
        col_corr_sel, col_corr_plot = st.columns([1, 3])
        
        with col_corr_sel:
            st.markdown("#### Choose Correlation Subset")
            corr_subset = st.radio(
                "Select Feature Class:",
                ["Mean Features", "Standard Error (SE) Features", "Worst Features", "Custom Selection"]
            )
            
            if corr_subset == "Mean Features":
                corr_cols = mean_features
            elif corr_subset == "Standard Error (SE) Features":
                corr_cols = se_features
            elif corr_subset == "Worst Features":
                corr_cols = worst_features
            else:
                corr_cols = st.multiselect(
                    "Select Features:",
                    options=all_features,
                    default=mean_features[:6]
                )
                
            st.info(f"Showing correlation for {len(corr_cols)} features.")
            
        with col_corr_plot:
            fig_corr = charts.plot_correlation_heatmap(df, corr_cols)
            st.plotly_chart(fig_corr, use_container_width=True)
            
    # ------------------ Tab 5: PCA Projection ------------------
    with tab_pca:
        st.header("Dimensionality Reduction: PCA Projection")
        st.markdown("""
        **Principal Component Analysis (PCA)** is a linear dimensionality reduction technique. Here, we project all **30 cell-nucleus features** 
        down to a **2-dimensional space** using a custom PCA algorithm implemented in **pure NumPy**. 
        This lets us see how well the features separate the two diagnosis classes visually.
        """)
        
        pca_cols_group = st.radio(
            "Select Features to Include in PCA:",
            ["All 30 Features", "Mean Features Only", "Worst Features Only"]
        )
        
        if pca_cols_group == "All 30 Features":
            pca_cols = all_features
        elif pca_cols_group == "Mean Features Only":
            pca_cols = mean_features
        else:
            pca_cols = worst_features
            
        fig_pca = charts.plot_pca_projection(df, pca_cols)
        st.plotly_chart(fig_pca, use_container_width=True)
        
    # ------------------ Tab 6: NumPy/Pandas Educational Concepts ------------------
    with tab_edu:
        st.header("📚 NumPy & Pandas Lecture Implementation Mapping")
        st.markdown("This dashboard was constructed directly mapping key data science concepts from the course curriculum:")
        
        st.subheader("1. NumPy: Array Operations & Linear Algebra (PCA)")
        st.markdown("""
        The Principal Component Analysis (PCA) tab is built using pure NumPy functions rather than scikit-learn's solver, demonstrating:
        *   **Array Creation** (`df.to_numpy()` to create NumPy arrays from Pandas structures).
        *   **Broadcasting & Reshaping** (`X - X.mean(axis=0)` subtracts the column-wise mean vector of shape `(30,)` from the feature matrix `(569, 30)` using implicit broadcasting).
        *   **Basic Matrix Operations** (`np.dot` / `@` for matrix multiplication; `np.cov` for variance; `np.linalg.eigh` for symmetric matrix eigenvalue decomposition).
        *   **Array Indexing & Slicing** (`eigenvectors[:, sorted_indices]` and reversing arrays with `[::-1]`).
        """)
        
        with st.expander("🔍 View Custom NumPy PCA Implementation Code"):
            st.code("""
def run_numpy_pca(df, feature_cols, n_components=2):
    # 1. Extract feature matrix X (Array Creation)
    X = df[feature_cols].to_numpy()
    
    # 2. Mean centering using broadcasting subtraction (Broadcasting)
    mean_vec = X.mean(axis=0)
    X_centered = X - mean_vec
    
    # 3. Standardization (Broadcasting)
    std_vec = X_centered.std(axis=0)
    std_vec[std_vec == 0] = 1.0
    X_scaled = X_centered / std_vec
    
    # 4. Covariance matrix calculation (Basic Operations)
    N = X_scaled.shape[0]
    cov_matrix = np.dot(X_scaled.T, X_scaled) / (N - 1)
    
    # 5. Eigenvalue decomposition (Linear Algebra)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # 6. Sort eigenvalues and eigenvectors in descending order (Indexing/Slicing)
    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[sorted_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    
    # 7. Select top n_components and Project data (Matrix Dot Product)
    selected_vectors = sorted_eigenvectors[:, :n_components]
    X_pca = np.dot(X_scaled, selected_vectors)
    
    # 8. Explained Variance Ratio
    total_variance = np.sum(sorted_eigenvalues)
    explained_variance_ratio = sorted_eigenvalues[:n_components] / total_variance
    
    return X_pca, explained_variance_ratio
            """, language="python")
            
        st.subheader("2. Pandas: Data Wranging & Reshaping")
        st.markdown("""
        All data load, filters, and pivot summaries use standard Pandas structures:
        *   **I/O with CSV** (`pd.read_csv("wdbc.csv")` to load the dataset).
        *   **Subsetting & Modifying** (`df[df["diagnosis"].isin(selected_diagnoses)]` and slicing records using boolean masks).
        *   **Missing Data Checks** (Running `df.isnull().sum()` on startup to detect any incomplete rows).
        *   **Aggregating & Grouping** (Using `.groupby("diagnosis").mean()` to find diagnostic profiles).
        *   **Reshaping (Pivot, Melt, Crosstab)** (Generating binned diagnosis counts using `pd.crosstab` and reshaping using `.melt` for clustered bar charts).
        """)
        
        with st.expander("🔍 View Pandas Crosstab & Melt Code"):
            st.code("""
# 1. Bin feature using cut
df_bins["Feature Bin"] = pd.cut(df_bins[feature_name], bins=5)

# 2. Create contingency table using crosstab (Reshaping)
ct = pd.crosstab(df_bins["Feature Bin"], df_bins["diagnosis"])
ct.columns = ["Benign", "Malignant"]
ct = ct.reset_index()

# 3. Melt dataframe for plotting (Pivot/Melt/Reshape)
ct_melted = ct.melt(
    id_vars="Feature Bin", 
    value_vars=["Benign", "Malignant"], 
    var_name="Diagnosis", 
    value_name="Count"
)
            """, language="python")

if __name__ == "__main__":
    main()
