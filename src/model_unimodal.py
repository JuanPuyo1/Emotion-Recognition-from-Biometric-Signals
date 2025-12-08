import torch
import torch.nn as nn


class UnimodalCNN(nn.Module):
    def __init__(self):
        super(UnimodalCNN, self).__init__()

        # Block 1: Input (Batch, 1, 1000) -> Output (Batch, 16, 500)
        self.layer1 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32,
                      kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )

        # Block 2: Output (Batch, 32, 250)
        self.layer2 = nn.Sequential(
            nn.Conv1d(in_channels=32, out_channels=64,
                      kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )

        # Block 3: Output (Batch, 64, 125)
        self.layer3 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128,
                      kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2)
        )

        # Final Classifier

        self.fc = nn.Linear(128, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x shape: (Batch, 1, Length)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)

        # Global Average Pooling: (Batch, 64, Length_final) -> (Batch, 64)
        x = x.mean(dim=2)

        # Linear Head
        x = self.fc(x)

        return x
