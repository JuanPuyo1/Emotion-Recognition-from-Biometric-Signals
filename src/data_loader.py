import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset, DataLoader

class EmotionDataset(Dataset):
    def __init__(self, dataframe, root_dir, mode='train'):
        """
        Args:
            dataframe (pd.DataFrame): The subset of metadata (train, val, or test).
            root_dir (string): Directory with all the .npy files.
            mode (string): 'train', 'val', or 'test'. Controls augmentation/cropping.
        """
        self.metadata = dataframe
        self.root_dir = root_dir
        self.mode = mode
        self.target_len = 1000

    def __len__(self):
        return len(self.metadata)

    def __getitem__(self, idx):
        # 1. Get file path
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        row = self.metadata.iloc[idx]
        file_name = row['file_name']
        file_path = os.path.join(self.root_dir, file_name)
        
        # 2. Load the signal (.npy)
        # Expected shape: (Time_Steps, Channels) -> e.g., (1000, 2)
        try:
            signal = np.load(file_path, allow_pickle=True).astype(np.float32)
            
            # Handle NaNs and Infs immediately
            if np.isnan(signal).any() or np.isinf(signal).any():
                signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
                
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            # Return a zero tensor of correct shape to avoid crashing, or raise
            signal = np.zeros((self.target_len, 2), dtype=np.float32)

        # Handle Variable Lengths (Crop or Pad to self.target_len)
        L, C = signal.shape
        if L > self.target_len:
            if self.mode == 'train':
                # Random Crop
                start = np.random.randint(0, L - self.target_len)
            else:
                # Center Crop (Deterministic)
                start = (L - self.target_len) // 2
            signal = signal[start:start+self.target_len, :]
        elif L < self.target_len:
            # Pad with zeros
            pad_len = self.target_len - L
            pad = np.zeros((pad_len, C), dtype=signal.dtype)
            signal = np.concatenate([signal, pad], axis=0)
        
        # 3. Transpose for PyTorch
        # PyTorch Conv1d expects (Channels, Length)
        # Transform (1000, 2) -> (2, 1000)
        signal = signal.transpose() 
        
        # 4. Get Label
        label = row['label']
        
        # 5. Return Tensors
        return torch.tensor(signal), torch.tensor(label, dtype=torch.float32)

def get_dataloaders(data_dir, metadata_path, batch_size=32, num_workers=2):
    """
    Creates Train, Val, and Test dataloaders using a Subject-Independent split.
    """
    # 1. Load Metadata
    df = pd.read_csv(metadata_path)
    
    # 2. Split Logic
    # Check if we should use the fixed numeric split (if IDs are large) or proportional
    # We use global_subject_id for splitting to ensure subject independence.
    
    subjects = df['global_subject_id'].unique()
    np.random.seed(42) # Reproducibility
    np.random.shuffle(subjects)
    
    # 80% Train, 10% Val, 10% Test
    n_subjects = len(subjects)
    n_train = int(0.8 * n_subjects)
    n_val = int(0.1 * n_subjects)
    
    train_subs = subjects[:n_train]
    val_subs = subjects[n_train:n_train+n_val]
    test_subs = subjects[n_train+n_val:]
    
    train_df = df[df['global_subject_id'].isin(train_subs)]
    val_df = df[df['global_subject_id'].isin(val_subs)]
    test_df = df[df['global_subject_id'].isin(test_subs)]
    
    print(f"--- Data Split Statistics ---")
    print(f"Total Subjects: {n_subjects}")
    print(f"Train Samples: {len(train_df)} (Subjects: {len(train_subs)})")
    print(f"Val Samples:   {len(val_df)} (Subjects: {len(val_subs)})")
    print(f"Test Samples:  {len(test_df)} (Subjects: {len(test_subs)})")
    
    # 4. Create Datasets
    train_dataset = EmotionDataset(train_df, data_dir, mode='train')
    val_dataset   = EmotionDataset(val_df, data_dir, mode='val')
    test_dataset  = EmotionDataset(test_df, data_dir, mode='test')
    
    # 5. Create Loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    
    # Don't shuffle Val/Test usually, but for metrics it doesn't matter. 
    # Keeping False helps debugging specific cases.
    val_loader   = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader  = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader

# ==========================================
# SANITY CHECK (Run this file directly to test)
# ==========================================
if __name__ == "__main__":
    # Adjust paths for your local machine
    # Example: If you are running this from 'src/'
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    DATA_DIR = os.path.join(BASE_DIR, "data", "processed_data")
    META_PATH = os.path.join(BASE_DIR, "data", "metadata.csv")

    try:
        train, val, test = get_dataloaders(DATA_DIR, META_PATH)
        batch_data, batch_labels = next(iter(train))
        print(f"\nBatch Shape: {batch_data.shape}") # Should be [32, 2, 1000]
        print("Data Loader works perfectly!")
    except Exception as e:
        print(f"Error: {e}")
        print("Did you download the 'processed_data' folder from Drive to your local 'data/' folder?")