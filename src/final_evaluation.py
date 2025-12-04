import os
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from tqdm import tqdm
import sys

# Add current directory to sys.path
sys.path.append(os.getcwd())

from src.data_loader import get_dataloaders
from src.model_unimodal import UnimodalCNN
from src.model_fusion import FusionModel

def load_model(model_class, path, device):
    if not os.path.exists(path):
        print(f"Error: Model file not found at {path}")
        return None
    model = model_class().to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    model.eval()
    return model

def evaluate_model(model, loader, device, signal_idx=None, model_name="Model"):
    all_preds = []
    all_labels = []
    
    print(f"Evaluating {model_name} on Test Set...")
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc=model_name, leave=False):
            if signal_idx is not None:
                # Unimodal slicing
                x = inputs[:, signal_idx:signal_idx+1, :].to(device)
            else:
                # Fusion (full input)
                x = inputs.to(device)
                
            y = labels.to(device).unsqueeze(1)
            
            outputs = model(x)
            probs = torch.sigmoid(outputs)
            preds = (probs > 0.5).float()
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    return all_labels, all_preds

def print_metrics(labels, preds, model_name):
    acc = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds)
    print(f"\n=== {model_name} RESULTS ===")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(labels, preds, target_names=['Negative', 'Positive']))
    return acc, f1

def plot_confusion_matrix(labels, preds, model_name, save_dir):
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'])
    plt.title(f'Confusion Matrix: {model_name}')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f"confusion_matrix_{model_name.replace(' ', '_')}.png")
    plt.savefig(save_path)
    print(f"Confusion matrix saved to {save_path}")
    plt.close()

def main():
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    BASE_DIR = os.getcwd()
    DATA_DIR = os.path.join(BASE_DIR, "data", "processed_data")
    META_PATH = os.path.join(BASE_DIR, "data", "metadata.csv")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    RESULTS_DIR = os.path.join(BASE_DIR, "results")
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Load Test Data Only
    print("Loading Test Data...")
    _, _, test_loader = get_dataloaders(DATA_DIR, META_PATH, batch_size=32)
    
    # Define Models to Evaluate
    models_to_eval = [
        {
            "name": "Unimodal ECG",
            "class": UnimodalCNN,
            "path": "best_unimodal_ECG.pth",
            "signal_idx": 0
        },
        {
            "name": "Unimodal EDA",
            "class": UnimodalCNN,
            "path": "best_unimodal_EDA.pth",
            "signal_idx": 1
        },
        {
            "name": "Multimodal Fusion",
            "class": FusionModel,
            "path": "best_fusion_model.pth",
            "signal_idx": None
        }
    ]
    
    summary_results = []

    for item in models_to_eval:
        full_path = os.path.join(MODELS_DIR, item["path"])
        model = load_model(item["class"], full_path, device)
        
        if model:
            labels, preds = evaluate_model(model, test_loader, device, item["signal_idx"], item["name"])
            acc, f1 = print_metrics(labels, preds, item["name"])
            plot_confusion_matrix(labels, preds, item["name"], RESULTS_DIR)
            
            summary_results.append({
                "Model": item["name"],
                "Test Accuracy": acc,
                "Test F1": f1
            })
            
    # Print Final Summary Table
    print("\n" + "="*40)
    print("FINAL TEST SET SUMMARY")
    print("="*40)
    df = pd.DataFrame(summary_results)
    print(df.to_string(index=False))
    print("="*40)
    
    # Save summary to CSV
    df.to_csv(os.path.join(RESULTS_DIR, "final_test_metrics.csv"), index=False)

if __name__ == "__main__":
    main()

