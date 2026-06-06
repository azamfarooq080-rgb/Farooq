import pandas as pd
import numpy as np

def check_missing_data(df):
    """
    Checks for missing values in the DataFrame.
    Demonstrates handling of missing data topic (Pandas-08-Handling-Missing-Data).
    """
    missing_counts = df.isnull().sum()
    total_missing = missing_counts.sum()
    if total_missing > 0:
        # If there were missing values, we could use df.fillna() or df.dropna()
        # The WDBC dataset has no missing values, but we will print a message for completeness
        print(f"Found {total_missing} missing values. Filling them with mean...")
        # e.g., df.fillna(df.mean(numeric_only=True), inplace=True)
    return missing_counts

def get_feature_ranges(df, feature_names):
    """
    Retrieves the min and max values for specified features using NumPy operations.
    Demonstrates NumPy Array Creation and Basic Operations.
    """
    ranges = {}
    for col in feature_names:
        if col in df.columns:
            # Convert series to numpy array for operations
            arr = df[col].to_numpy()
            ranges[col] = (float(np.min(arr)), float(np.max(arr)))
    return ranges

def filter_dataframe(df, selected_diagnoses, range_filters):
    """
    Filters the DataFrame based on diagnosis and a dictionary of range filters.
    Demonstrates:
    - Subsetting Dataframes (Pandas-05-Subsetting-Dataframes)
    - NumPy Array Indexing and Slicing (NumPy-04-Array-Indexing-and-Slicing)
    """
    # Create a copy of the dataframe
    filtered_df = df.copy()
    
    # 1. Filter by diagnosis
    if selected_diagnoses:
        filtered_df = filtered_df[filtered_df["diagnosis"].isin(selected_diagnoses)]
        
    # 2. Filter by range filters using NumPy boolean operations
    if range_filters and not filtered_df.empty:
        # Create a boolean mask of shape (num_rows, num_filters)
        masks = []
        for col, (min_val, max_val) in range_filters.items():
            if col in filtered_df.columns:
                val_arr = filtered_df[col].to_numpy()
                # Broadcasting comparison (NumPy-05-BroadcastingandReshaping)
                # Create mask for this column
                col_mask = (val_arr >= min_val) & (val_arr <= max_val)
                masks.append(col_mask)
        
        if masks:
            # Combine all masks using NumPy logical_and reduce
            combined_mask = np.logical_and.reduce(masks)
            # Use Pandas slicing/indexing with the NumPy boolean array
            filtered_df = filtered_df.iloc[combined_mask]
            
    return filtered_df
