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

# Add current directory to sys.path
sys.path.append(os.getcwd())

from src.data_loader import get_dataloaders
from src.model_fusion import FusionModel
from src.model_unimodal import UnimodalCNN

def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    
    for inputs, labels in tqdm(loader, desc="Training", leave=False):
        # inputs: (Batch, 2, 1000) - passed directly to FusionModel
        x = inputs.to(device)
        y = labels.to(device).unsqueeze(1) # (Batch, 1)
        
        optimizer.zero_grad()
        outputs = model(x) # (Batch, 1)
        loss = criterion(outputs, y)
        
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * x.size(0)
        
    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="Validating", leave=False):
            x = inputs.to(device)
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

def evaluate_saved_model(model_path, model_class, loader, device, signal_idx=None):
    """
    Helper to load a saved model and evaluate it.
    If signal_idx is provided, it's a unimodal model requiring input slicing.
    If signal_idx is None, it's a fusion model taking full input.
    """
    if not os.path.exists(model_path):
        return 0.0
        
    try:
        model = model_class().to(device)
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in loader:
                if signal_idx is not None:
                    x = inputs[:, signal_idx:signal_idx+1, :].to(device)
                else:
                    x = inputs.to(device)
                
                y = labels.to(device).unsqueeze(1)
                outputs = model(x)
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                
        return f1_score(all_labels, np.array(all_preds))
    except Exception as e:
        print(f"Could not evaluate {model_path}: {e}")
        return 0.0

def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Paths
    BASE_DIR = os.getcwd()
    DATA_DIR = os.path.join(BASE_DIR, "data", "processed_data")
    META_PATH = os.path.join(BASE_DIR, "data", "metadata.csv")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    os.makedirs(MODELS_DIR, exist_ok=True)

    # Data Loaders
    print("Loading data...")
    train_loader, val_loader, test_loader = get_dataloaders(DATA_DIR, META_PATH, batch_size=32)

    # Class Weights
    train_labels = train_loader.dataset.metadata['label'].values
    classes = np.unique(train_labels)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_labels)
    pos_weight_val = weights[1]
    pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
    print(f"Class Weights: {weights}")
    print(f"Using pos_weight for BCEWithLogitsLoss: {pos_weight_val:.4f}")

    # Model, Loss, Optimizer
    model = FusionModel().to(device)
    
    # --- NEW: Load Pretrained Weights (Transfer Learning) ---
    print("\nChecking for pretrained unimodal weights...")
    ecg_path = os.path.join(MODELS_DIR, "best_unimodal_ECG.pth")
    eda_path = os.path.join(MODELS_DIR, "best_unimodal_EDA.pth")
    
    if os.path.exists(ecg_path) and os.path.exists(eda_path):
        print("Loading pretrained weights for ECG and EDA branches...")
        # Load state dicts. Note: UnimodalCNN state dicts include 'fc' layers, 
        # which are present in the branches but unused by FusionModel.forward().
        # This is fine and safe.
        model.ecg_branch.load_state_dict(torch.load(ecg_path))
        model.eda_branch.load_state_dict(torch.load(eda_path))
        
        # FREEZE BACKBONES: Prevent the good features from being destroyed
        for param in model.ecg_branch.parameters():
            param.requires_grad = False
        for param in model.eda_branch.parameters():
            param.requires_grad = False
            
        print("Pretrained weights loaded and BACKBONES FROZEN (Training Fusion Head Only).")
    else:
        print("Warning: Pretrained models not found. Training from scratch.")
    # --------------------------------------------------------

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = optim.Adam(model.parameters(), lr=1e-4)
    
    # Training Loop
    num_epochs = 50
    best_val_f1 = 0.0
    patience = 5
    patience_counter = 0
    best_val_loss = float('inf')
    
    print("\nStarting Fusion Model Training...")
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        
        # Checkpointing (Based on F1)
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            save_path = os.path.join(MODELS_DIR, "best_fusion_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"Model saved to {save_path} (New Best F1: {best_val_f1:.4f})")
            patience_counter = 0
        
        # Early Stopping (Based on Val Loss)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"Early Stopping Counter: {patience_counter}/{patience}")
            
        if patience_counter >= patience:
            print("Early stopping triggered.")
            break
            
    print("\nTraining Complete (Stage 1).")
    
    # --- STAGE 2: FINE-TUNING (Unfreezing) ---
    print("\n" + "="*40)
    print("STARTING STAGE 2: FINE-TUNING")
    print("="*40)
    
    # Load best model from Stage 1
    best_model_path = os.path.join(MODELS_DIR, "best_fusion_model.pth")
    if os.path.exists(best_model_path):
        model.load_state_dict(torch.load(best_model_path))
        print("Loaded best Stage 1 model.")
    
    # Unfreeze everything
    for param in model.parameters():
        param.requires_grad = True
    print("Backbones Unfrozen.")
    
    # New Optimizer with LOWER Learning Rate
    optimizer = optim.Adam(model.parameters(), lr=1e-5) # 10x smaller
    print("Optimizer reset with LR=1e-5")
    
    # Reset Early Stopping counters (but keep best_val_f1 to only overwrite if better)
    patience_counter = 0
    best_val_loss = float('inf')
    num_epochs_stage2 = 20
    
    for epoch in range(num_epochs_stage2):
        print(f"\nEpoch {epoch+1}/{num_epochs_stage2} (Fine-Tuning)")
        
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_f1 = validate(model, val_loader, criterion, device)
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), best_model_path)
            print(f"Model saved to {best_model_path} (New Best F1: {best_val_f1:.4f})")
            patience_counter = 0
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"Early Stopping Counter: {patience_counter}/{patience}")
            
        if patience_counter >= patience:
            print("Early stopping triggered (Stage 2).")
            break
            
    print("\nStage 2 Complete.")
    
    # Comparison
    print("\n" + "="*40)
    print("PHASE 3 COMPARISON RESULTS (Validation Set)")
    print("="*40)
    
    # Load and evaluate Unimodal models
    ecg_path = os.path.join(MODELS_DIR, "best_unimodal_ECG.pth")
    eda_path = os.path.join(MODELS_DIR, "best_unimodal_EDA.pth")
    
    ecg_f1 = evaluate_saved_model(ecg_path, UnimodalCNN, val_loader, device, signal_idx=0)
    eda_f1 = evaluate_saved_model(eda_path, UnimodalCNN, val_loader, device, signal_idx=1)
    
    print(f"{'Model':<20} | {'Best F1-Score':<15}")
    print("-" * 40)
    print(f"{'Unimodal ECG':<20} | {ecg_f1:.4f}")
    print(f"{'Unimodal EDA':<20} | {eda_f1:.4f}")
    print(f"{'Multimodal Fusion':<20} | {best_val_f1:.4f}")
    print("="*40)

if __name__ == "__main__":
    main()

