Experiment 1 – Add Dropout to UnimodalCNN

Goal:
Evaluate whether adding a Dropout(0.5) layer before the classifier improves generalization and Negative recall.

Code Changes:
Modified src/model_unimodal.py

Added
self.dropout = nn.Dropout(0.5)
in __init__

Applied dropout before linear layer in forward()
x = self.dropout(x)

Experiment Results (Test Set):
| Model        | Baseline F1 | Dropout F1 | Change    |
| ------------ | ----------: | ---------: | --------- |
| Unimodal ECG |      0.8303 |     0.8187 | ↓ worse   |
| Unimodal EDA |      0.8187 |     0.8049 | ↓ worse   |
| Fusion       |      0.8133 |     0.8133 | no change |

Observations:

ECG Unimodal collapsed and predicted no Negative samples (recall = 0.00).

Dropout reduced model capacity too much → made majority-class bias worse.

EDA unimodal also decreased slightly in performance.

Conclusion:
Dropout does not improve performance for this architecture.
We will not adopt this change in the final model.


-----------------------------------------------------------------------------------------------------------------------------

Experiment 2 – Adjust Learning Rate (1e-4 → 2e-4)

Goal:
Test whether increasing the learning rate improves generalization and Negative-class recall in the unimodal models.

Code Changes:
Modified learning rate in src/train_unimodal.py:
optimizer = torch.optim.Adam(model.parameters(), lr=2e-4)

No architectural changes were made.

Results (Test Set):
| Model        | Baseline F1 | Experiment 2 F1 | Change |
| ------------ | ----------: | --------------: | ------ |
| Unimodal ECG |      0.8303 |          0.8303 | ➖ none |
| Unimodal EDA |      0.8187 |          0.8187 | ➖ none |
| Fusion       |      0.8133 |          0.8133 | ➖ none |

Observations:

Changing the learning rate did not influence accuracy or F1.

Negative recall remained low (particularly for EDA).

The model's limitations appear to be architectural, not optimization-related.

Conclusion:
Learning rate adjustment does not improve performance.
The next experiments should focus on increasing model capacity.

-----------------------------------------------------------------------------------------------------------------------------

Experiment 3 – Increase Model Capacity (More Convolution Channels)

Goal:
Test whether increasing the expressiveness of UnimodalCNN improves performance and especially the detection of Negative emotion.

Model Changes:
Replaced convolution channels:
| Layer | Old → New |
| ----- | --------- |
| Conv1 | 16 → 32   |
| Conv2 | 32 → 64   |
| Conv3 | 64 → 128  |

Updated final layer: self.fc = nn.Linear(128, 1)
Updated FusionModel input size (128+128 = 256).

Results (Test Set):
| Model        | Baseline F1 | Exp3 F1 | Change         |
| ------------ | ----------: | ------: | -------------- |
| Unimodal ECG |      0.8303 |  0.8303 | ➖ same         |
| Unimodal EDA |      0.8187 |  0.8187 | ➖ same         |
| Fusion       |      0.8133 |  0.8073 | ↓ slight drop   |

Negative recall:

ECG: remained low (0.15)

EDA: 0.00 (predicts all Positive)

Fusion: small improvement but overall performance decreased

Conclusion:
Increasing model capacity did not improve results.
This suggests that the limitations come from the dataset (imbalance & noisy labels), not from insufficient model complexity.
The baseline models remain the best-performing configuration.