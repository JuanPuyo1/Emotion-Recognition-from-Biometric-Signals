import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score
from tqdm import tqdm
import sys

# Add current directory to sys.path to allow imports
sys.path.append(os.getcwd())

from src.data_loader import get_dataloaders
from src.model_unimodal import UnimodalCNN

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

def train_one_epoch(model, loader, criterion, optimizer, device, signal_idx):
    model.train()
    running_loss = 0.0
    
    for inputs, labels in tqdm(loader, desc="Training", leave=False):
        # inputs: (Batch, 2, 1000)
        # Select signal
        x = inputs[:, signal_idx:signal_idx+1, :].to(device) # (Batch, 1, 1000)
        y = labels.to(device).unsqueeze(1) # (Batch, 1)
        
        optimizer.zero_grad()
        outputs = model(x) # (Batch, 1)
        loss = criterion(outputs, y)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * x.size(0)
        
    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss

def validate(model, loader, criterion, device, signal_idx):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="Validating", leave=False):
            x = inputs[:, signal_idx:signal_idx+1, :].to(device)
            y = labels.to(device).unsqueeze(1)
            
            outputs = model(x)
            loss = criterion(outputs, y)
            
            running_loss += loss.item() * x.size(0)
            
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            
    epoch_loss = running_loss / len(loader.dataset)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    return epoch_loss, acc, f1

def main():
    parser = argparse.ArgumentParser(description='Train Unimodal CNN')
    parser.add_argument('--signal', type=str, required=True, choices=['ECG', 'EDA'], help='Signal to train on: ECG or EDA')
    args = parser.parse_args()
    
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    BASE_DIR = os.getcwd() # Assuming running from root
    DATA_DIR = os.path.join(BASE_DIR, "data", "processed_data")
    META_PATH = os.path.join(BASE_DIR, "data", "metadata.csv")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Data Loaders
    print("Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders(DATA_DIR, META_PATH, batch_size=32)
    
    # Determine Signal Index
    # Loader returns (Batch, 2, 1000). 0=ECG, 1=EDA
    signal_idx = 0 if args.signal == 'ECG' else 1
    print(f"Training on {args.signal} (Channel Index: {signal_idx})")

    # Class Weights
    train_labels = train_loader.dataset.metadata['label'].values
    classes = np.unique(train_labels)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_labels)
    pos_weight_val = weights[1]
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
    print(f"Class Weights: {weights}")
    print(f"Using pos_weight for BCEWithLogitsLoss: {pos_weight_val:.4f}")

    # Model, Loss, Optimizer
    model = UnimodalCNN().to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=1e-4) # Standard LR
    
    # Training Loop
    num_epochs = 50
    best_val_f1 = 0.0
    patience = 5
    patience_counter = 0
    best_val_loss = float('inf') # For early stopping based on Loss as requested
    
    # Note: Prompt says "Stop training if Validation Loss has not improved for 5 consecutive epochs."
    # But checkpointing is based on F1 ("If improved, save the model").
    # These are distinct conditions.
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, signal_idx)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device, signal_idx)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        
        # Checkpointing (Based on F1)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_path = os.path.join(MODELS_DIR, f"best_unimodal_{args.signal}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path} (New Best F1: {best_val_f1:.4f})")
            # Reset early stopping counter if model improves
            patience_counter = 0
            
        # Early Stopping (Based on Val Loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # patience_counter = 0 # Do not reset on loss if tracking F1 for "Best" model, but prompt said stop if loss doesn't improve.
            # Standard practice: stop if loss doesn't improve, but save best metric.
            # We will stick to the prompt's requirement: Stop if Val Loss not improved for 5 epochs.
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"Early Stopping Counter: {patience_counter}/{patience}")
            
        if patience_counter >= patience:
            print("Early stopping triggered.")
            break
            
    print("Training Complete.")

if __name__ == "__main__":
    main()

