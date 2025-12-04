import os
import numpy as np
import pandas as pd
from tqdm import tqdm
import sys

# Add src to path
sys.path.append(os.getcwd())
from src.data_loader import get_dataloaders

def check_data():
    BASE_DIR = os.getcwd()
    DATA_DIR = os.path.join(BASE_DIR, "data", "processed_data")
    META_PATH = os.path.join(BASE_DIR, "data", "metadata.csv")
    
    print("Initializing Data Loaders...")
    train_loader, _, _ = get_dataloaders(DATA_DIR, META_PATH, batch_size=32, num_workers=0)
    
    print("Checking Training Data for NaNs/Infs and Range...")
    
    has_nan = False
    has_inf = False
    min_val = float('inf')
    max_val = float('-inf')
    
    # Check first few batches
    for i, (inputs, labels) in enumerate(tqdm(train_loader)):
        # inputs: (Batch, 2, 1000)
        ecg = inputs[:, 0, :]
        eda = inputs[:, 1, :]
        
        if torch.isnan(inputs).any():
            has_nan = True
            print(f"Batch {i} has NaNs!")
            break
        if torch.isinf(inputs).any():
            has_inf = True
            print(f"Batch {i} has Infs!")
            break
            
        min_val = min(min_val, inputs.min().item())
        max_val = max(max_val, inputs.max().item())
        
        if i > 10: break # Just check first 10 batches
        
    print(f"Data Check Results:")
    print(f"Has NaN: {has_nan}")
    print(f"Has Inf: {has_inf}")
    print(f"Min Value: {min_val}")
    print(f"Max Value: {max_val}")

if __name__ == "__main__":
    import torch
    check_data()

