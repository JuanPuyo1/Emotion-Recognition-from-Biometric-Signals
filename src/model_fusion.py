import torch
import torch.nn as nn
import sys
import os

# Ensure we can import from src
sys.path.append(os.getcwd())

from src.model_unimodal import UnimodalCNN

class FusionModel(nn.Module):
    def __init__(self):
        super(FusionModel, self).__init__()
        
        # Initialize branches
        # We use instances of UnimodalCNN but will extract features
        # before the final classification head.
        self.ecg_branch = UnimodalCNN()
        self.eda_branch = UnimodalCNN()
        
        # Fusion Head
        # Input dim = 64 (ECG output) + 64 (EDA output) = 128
        self.fusion_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(64, 1)
        )

    def forward_branch(self, branch, x):
        """
        Helper to pass input through the convolutional layers of a branch
        and extract the feature vector before the final classification layer.
        
        This works with the improved UnimodalCNN architecture.
        """
        # Pass through all convolutional layers
        x = branch.layer1(x)
        x = branch.layer2(x)
        x = branch.layer3(x)
        x = branch.layer4(x)  # New layer in improved model
        
        # Apply adaptive pooling: (Batch, 64, Length) -> (Batch, 64, 1)
        x = branch.adaptive_pool(x)
        
        # Flatten: (Batch, 64, 1) -> (Batch, 64)
        x = x.squeeze(-1)
        
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (Batch, 2, 1000)
        
        # Slice inputs: Channel 0 is ECG, Channel 1 is EDA
        x_ecg = x[:, 0:1, :] # (Batch, 1, 1000)
        x_eda = x[:, 1:2, :] # (Batch, 1, 1000)
        
        # Get features from each branch
        h1 = self.forward_branch(self.ecg_branch, x_ecg) # (Batch, 64)
        h2 = self.forward_branch(self.eda_branch, x_eda) # (Batch, 64)
        
        # Fusion: Concatenate feature vectors
        h_combined = torch.cat((h1, h2), dim=1) # (Batch, 128)
        
        # Final Classification
        out = self.fusion_head(h_combined) # (Batch, 1)
        
        return out
