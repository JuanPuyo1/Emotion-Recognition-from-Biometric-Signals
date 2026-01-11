import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
from tqdm import tqdm
import sys

# Add current directory to sys.path to allow imports
sys.path.append(os.getcwd())

from src.data_loader import get_dataloaders
from src.model_unimodal import UnimodalCNN

# Focal Loss Implementation
class FocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, inputs, targets):
        probs = torch.sigmoid(inputs)
        probs = torch.clamp(probs, min=1e-7, max=1-1e-7)
        
        # Calculate p_t
        p_t = probs * targets + (1 - probs) * (1 - targets)
        
        # Calculate focal weight
        focal_weight = (1 - p_t) ** self.gamma
        
        # Calculate alpha weight
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        
        # BCE loss
        bce_loss = -(targets * torch.log(probs) + (1 - targets) * torch.log(1 - probs))
        
        # Focal loss
        focal_loss = alpha_t * focal_weight * bce_loss
        
        return focal_loss.mean()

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
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item() * x.size(0)
        
    epoch_loss = running_loss / len(loader.dataset)
    return epoch_loss

def validate(model, loader, criterion, device, signal_idx):
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    all_probs = []
    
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
            all_probs.extend(probs.cpu().numpy())
            
    epoch_loss = running_loss / len(loader.dataset)
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)
    
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, zero_division=0)
    
    # Calculate confusion matrix to check if model is predicting both classes
    cm = confusion_matrix(all_labels, all_preds)
    
    return epoch_loss, acc, f1, cm

def main():
    parser = argparse.ArgumentParser(description='Train Unimodal CNN')
    parser.add_argument('--signal', type=str, required=True, choices=['ECG', 'EDA'], 
                       help='Signal to train on: ECG or EDA')
    parser.add_argument('--lr', type=float, default=5e-4, 
                       help='Learning rate (default: 5e-4)')
    parser.add_argument('--dropout', type=float, default=0.4, 
                       help='Dropout rate (default: 0.4)')
    parser.add_argument('--epochs', type=int, default=50, 
                       help='Number of epochs (default: 50)')
    parser.add_argument('--loss', type=str, default='focal', choices=['focal', 'bce'],
                       help='Loss function: focal or bce (default: focal)')
    parser.add_argument('--focal_alpha', type=float, default=0.35,
                       help='Focal loss alpha parameter (default: 0.35)')
    parser.add_argument('--focal_gamma', type=float, default=2.0,
                       help='Focal loss gamma parameter (default: 2.0)')
    args = parser.parse_args()
    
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
    
    # Determine Signal Index
    signal_idx = 0 if args.signal == 'ECG' else 1
    print(f"Training on {args.signal} (Channel Index: {signal_idx})")

    # Class Weights
    train_labels = train_loader.dataset.metadata['label'].values
    classes = np.unique(train_labels)
    weights = compute_class_weight(class_weight='balanced', classes=classes, y=train_labels)
    
    print(f"Class Distribution:")
    print(f"  Negative (0): {np.sum(train_labels == 0)} samples")
    print(f"  Positive (1): {np.sum(train_labels == 1)} samples")
    print(f"Class Weights: {weights}")

    # Model with configurable dropout
    model = UnimodalCNN(dropout_rate=args.dropout).to(device)
    
    # Loss function selection
    if args.loss == 'focal':
        criterion = FocalLoss(alpha=args.focal_alpha, gamma=args.focal_gamma)
        print(f"Using Focal Loss (alpha={args.focal_alpha}, gamma={args.focal_gamma})")
    else:
        pos_weight_val = weights[1] * 2.0
        pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32).to(device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        print(f"Using BCE Loss with pos_weight={pos_weight_val:.4f}")
    
    # Optimizer with weight decay for regularization
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    
    # Learning rate scheduler - reduces LR when validation loss plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-6
    )
    
    # Training Loop
    num_epochs = args.epochs
    best_val_f1 = 0.0
    best_val_acc = 0.0
    patience = 7  # Increased patience
    patience_counter = 0
    best_val_loss = float('inf')
    
    print(f"\nStarting Training for {num_epochs} epochs...")
    print(f"Hyperparameters: LR={args.lr}, Dropout={args.dropout}, Loss={args.loss}")
    print("="*60)
    
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device, signal_idx)
        val_loss, val_acc, val_f1, cm = validate(model, val_loader, criterion, device, signal_idx)
        
        # Update learning rate based on validation loss
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]['lr']
        
        # Print LR change if it happened
        if old_lr != current_lr:
            print(f"Learning rate reduced: {old_lr:.6f} -> {current_lr:.6f}")
        
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f} | LR: {current_lr:.6f}")
        print(f"Confusion Matrix:\n{cm}")
        
        # Check if model is stuck predicting only one class
        if cm.shape == (2, 2):
            neg_recall = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
            pos_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0
            print(f"Negative Recall: {neg_recall:.4f} | Positive Recall: {pos_recall:.4f}")
            
            # Warning if model predicts only one class
            if cm[0, 1] == 0 or cm[1, 0] == 0:
                print("⚠️  WARNING: Model may be predicting only one class!")
        
        # Checkpointing - Save if BOTH F1 and Accuracy improve
        # AND the model is predicting both classes reasonably
        improved = False
        
        # Calculate per-class recalls to ensure balanced predictions
        if cm.shape == (2, 2):
            neg_recall = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
            pos_recall = cm[1, 1] / (cm[1, 0] + cm[1, 1]) if (cm[1, 0] + cm[1, 1]) > 0 else 0
            
            # CRITICAL: Only save if model predicts BOTH classes with reasonable recall
            # Minimum 10% recall on each class to avoid degenerate solutions
            both_classes_predicted = (neg_recall >= 0.10) and (pos_recall >= 0.10)
            
            if both_classes_predicted:
                if val_f1 > best_val_f1 and val_acc > best_val_acc:
                    improved = True
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
                elif val_f1 > best_val_f1 + 0.02:  # Significant F1 improvement
                    improved = True
                    best_val_f1 = val_f1
                    best_val_acc = val_acc
            else:
                print(f"⚠️  Model rejected: Not predicting both classes (Neg: {neg_recall:.2%}, Pos: {pos_recall:.2%})")
        else:
            print("⚠️  Warning: Confusion matrix shape unexpected")
            
        if improved:
            save_path = os.path.join(MODELS_DIR, f"best_unimodal_{args.signal}.pth")
            torch.save(model.state_dict(), save_path)
            print(f"✓ Model saved to {save_path} (F1: {best_val_f1:.4f}, Acc: {best_val_acc:.4f})")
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
    
    print("\n" + "="*60)
    print("Training Complete!")
    print(f"Best Validation F1: {best_val_f1:.4f}")
    print(f"Best Validation Accuracy: {best_val_acc:.4f}")
    print("="*60)

if __name__ == "__main__":
    main()
