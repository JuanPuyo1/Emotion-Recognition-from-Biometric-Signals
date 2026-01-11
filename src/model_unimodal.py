import torch
import torch.nn as nn

class UnimodalCNN(nn.Module):
    """
    Improved 1D CNN for physiological signal classification (ECG or EDA).
    
    Enhancements over baseline:
    - Deeper architecture (4 conv blocks)
    - Residual-like connections via wider receptive fields
    - Progressive channel expansion
    - Stronger regularization (dropout + weight decay)
    - Adaptive pooling for robustness
    - Batch normalization for stable training
    
    Designed to handle class imbalance in emotion recognition.
    """
    def __init__(self, dropout_rate=0.4):
        super(UnimodalCNN, self).__init__()
        
        # Block 1: Initial feature extraction
        # Input: (Batch, 1, 1000) -> Output: (Batch, 32, 500)
        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),  # Less dropout in early layers
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Block 2: Intermediate feature extraction
        # Output: (Batch, 64, 250)
        self.layer2 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.75),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Block 3: Deep feature extraction
        # Output: (Batch, 128, 125)
        self.layer3 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Block 4: Feature compression back to 64 channels
        # Output: (Batch, 64, 62)
        # This matches the expected input size for FusionModel
        self.layer4 = nn.Sequential(
            nn.Conv1d(in_channels=128, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Adaptive pooling for consistent output regardless of input length
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        
        # Classification head with strong regularization
        self.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1)
        )
        
        # Initialize weights for better convergence
        self._initialize_weights()
    
    def _initialize_weights(self):
        """
        Initialize weights using He initialization for ReLU networks.
        Helps with gradient flow and prevents dead neurons.
        """
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                # Initialize bias slightly negative to counteract class imbalance
                # This encourages the model to predict negative class more often initially
                nn.init.constant_(m.bias, -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (Batch, 1, Length)
        
        Returns:
            Output logits of shape (Batch, 1)
        """
        # Convolutional feature extraction
        x = self.layer1(x)      # (B, 32, 500)
        x = self.layer2(x)      # (B, 64, 250)
        x = self.layer3(x)      # (B, 128, 125)
        x = self.layer4(x)      # (B, 64, 62)
        
        # Global pooling: (Batch, 64, Length) -> (Batch, 64, 1)
        x = self.adaptive_pool(x)
        
        # Flatten: (Batch, 64, 1) -> (Batch, 64)
        x = x.squeeze(-1)
        
        # Classification head
        x = self.fc(x)
        
        return x


class AttentionUnimodalCNN(nn.Module):
    """
    Alternative architecture with attention mechanism.
    Can be used if the basic model still struggles with class imbalance.
    """
    def __init__(self, dropout_rate=0.4):
        super(AttentionUnimodalCNN, self).__init__()
        
        # Feature extraction (same as UnimodalCNN)
        self.layer1 = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.5),
            nn.MaxPool1d(2, 2)
        )
        
        self.layer2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.75),
            nn.MaxPool1d(2, 2)
        )
        
        self.layer3 = nn.Sequential(
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.MaxPool1d(2, 2)
        )
        
        self.layer4 = nn.Sequential(
            nn.Conv1d(128, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.MaxPool1d(2, 2)
        )
        
        # Attention mechanism
        self.attention = nn.Sequential(
            nn.Conv1d(64, 1, kernel_size=1),
            nn.Softmax(dim=2)
        )
        
        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)
        
        self.fc = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(64, 1)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, -0.5)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        # Apply attention
        attn_weights = self.attention(x)  # (B, 1, Length)
        x = x * attn_weights  # Weighted features
        
        # Global pooling
        x = self.adaptive_pool(x)
        x = x.squeeze(-1)
        
        x = self.fc(x)
        return x
