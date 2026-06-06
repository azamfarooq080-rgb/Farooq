import urllib.request
import pandas as pd
import numpy as np
import os

def download_wdbc_dataset():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
    output_dir = os.path.dirname(os.path.abspath(__file__))
    output_path = os.path.join(output_dir, "wdbc.csv")
    
    print(f"Downloading dataset from {url}...")
    try:
        # Download the file
        temp_file, _ = urllib.request.urlretrieve(url)
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        return False
        
    # Feature names
    feature_names = [
        "radius", "texture", "perimeter", "area", "smoothness",
        "compactness", "concavity", "concave_points", "symmetry", "fractal_dimension"
    ]
    
    # Generate the 30 column names (10 mean, 10 se, 10 worst)
    cols = ["id", "diagnosis"]
    for stat in ["mean", "se", "worst"]:
        for name in feature_names:
            cols.append(f"{name}_{stat}")
            
    print("Parsing dataset with Pandas...")
    # Read the data into a DataFrame
    df = pd.read_csv(temp_file, header=None, names=cols)
    
    # Save to CSV in our directory
    df.to_csv(output_path, index=False)
    print(f"Dataset successfully saved to {output_path}")
    print(f"Dataset shape: {df.shape}")
    
    # Verify basics using NumPy and Pandas
    # Show value counts of diagnosis
    diagnosis_counts = df["diagnosis"].value_counts()
    print("Diagnosis distribution:")
    print(diagnosis_counts)
    
    return True

if __name__ == "__main__":
    download_wdbc_dataset()
