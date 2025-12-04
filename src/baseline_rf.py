import os
import sys
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from scipy.stats import skew

# Ensure we can import data_loader if running from root or src
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from data_loader import get_dataloaders
except ImportError:
    # Fallback if running from root without src in path
    from src.data_loader import get_dataloaders

def extract_features(batch_data):
    """
    Extracts statistical features from the raw signal batch.
    
    Args:
        batch_data (torch.Tensor): Shape [Batch_Size, 2, 1000]
                                   Channel 0 = ECG, Channel 1 = EDA
    
    Returns:
        np.ndarray: Shape [Batch_Size, 10] (5 features * 2 channels)
    """
    # Convert to numpy for statistical processing
    # Shape: (B, 2, 1000)
    data = batch_data.numpy()
    
    # Separate channels
    ecg = data[:, 0, :] # (B, 1000)
    eda = data[:, 1, :] # (B, 1000)
    
    # Define feature extraction helper
    def get_stats(signal_array):
        # signal_array shape: (B, L)
        mean = np.mean(signal_array, axis=1, keepdims=True)
        std = np.std(signal_array, axis=1, keepdims=True)
        min_val = np.min(signal_array, axis=1, keepdims=True)
        max_val = np.max(signal_array, axis=1, keepdims=True)
        # Skewness (requires scipy)
        skew_val = skew(signal_array, axis=1)
        skew_val = skew_val.reshape(-1, 1) # Ensure (B, 1)
        
        return np.hstack([mean, std, min_val, max_val, skew_val])

    # Extract features for both
    ecg_features = get_stats(ecg) # (B, 5)
    eda_features = get_stats(eda) # (B, 5)
    
    # Combine
    features = np.hstack([ecg_features, eda_features]) # (B, 10)
    return features

def process_loader(dataloader, description="Processing"):
    """
    Iterates through a dataloader, extracts features, and collects labels.
    """
    print(f"--- {description} ---")
    all_features = []
    all_labels = []
    
    # No gradient needed for feature extraction
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(dataloader):
            # data: [B, 2, 1000], target: [B]
            features = extract_features(data)
            
            all_features.append(features)
            all_labels.append(target.numpy())
            
            if (batch_idx + 1) % 10 == 0:
                print(f"Batch {batch_idx + 1}/{len(dataloader)} processed...")

    X = np.vstack(all_features)
    y = np.concatenate(all_labels)
    return X, y

def main():
    # 1. Setup Paths
    # Assuming script is in src/, processed_data is in data/processed_data
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data", "processed_data")
    META_PATH = os.path.join(BASE_DIR, "data", "metadata.csv")
    
    # 2. Set Seeds for Reproducibility
    np.random.seed(42)
    torch.manual_seed(42)
    
    print("Initializing Phase 1: Statistical Baseline (Random Forest)...")
    
    # 3. Load Data
    # get_dataloaders handles splitting
    train_loader, val_loader, test_loader = get_dataloaders(DATA_DIR, META_PATH, batch_size=64)
    
    # 4. Extract Features
    # We use Train for training, and Test for final evaluation. 
    # Validation is less critical for RF unless we tune hyperparams, but we'll skip tuning for baseline.
    print("\nExtracting Features from Training Set...")
    X_train, y_train = process_loader(train_loader, "Training Data")
    
    print("\nExtracting Features from Test Set...")
    X_test, y_test = process_loader(test_loader, "Test Data")
    
    print(f"\nFeature Matrix Shapes:")
    print(f"Train: X={X_train.shape}, y={y_train.shape}")
    print(f"Test:  X={X_test.shape}, y={y_test.shape}")
    
    # 5. Train Model
    print("\nTraining Random Forest Classifier...")
    clf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    
    # 6. Evaluate
    print("\nEvaluating on Test Set...")
    y_pred = clf.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=['Negative', 'Positive'])
    
    print(f"\nTest Accuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(report)
    
    # Optional: Feature Importance
    print("\nFeature Importance:")
    feature_names = [
        "ECG_Mean", "ECG_Std", "ECG_Min", "ECG_Max", "ECG_Skew",
        "EDA_Mean", "EDA_Std", "EDA_Min", "EDA_Max", "EDA_Skew"
    ]
    importances = clf.feature_importances_
    indices = np.argsort(importances)[::-1]
    for f in range(X_train.shape[1]):
        print(f"{f+1}. {feature_names[indices[f]]}: {importances[indices[f]]:.4f}")

if __name__ == "__main__":
    main()

