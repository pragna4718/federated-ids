"""
models/ids_net.py
=================
MLP architecture for intrusion detection.

Used by FL clients for local training and aggregation.
Also used as the global model maintained by the FL server.

Architecture
------------
  Input  (77 features)
    → Linear(77, 256) + BatchNorm + ReLU + Dropout(0.3)
    → Linear(256, 128) + BatchNorm + ReLU + Dropout(0.2)
    → Linear(128, 64)  + BatchNorm + ReLU
    → Linear(64, n_classes)

Design rationale:
  - Three hidden layers give sufficient capacity for 15-class IDS.
  - BatchNorm stabilises training across heterogeneous client data.
  - Dropout prevents overfitting on small minority-class clients.

Author: Federated-IDS Project – Phase 8
"""

from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class IDSNet(nn.Module):
    """
    Multi-Layer Perceptron for multi-class intrusion detection.

    Parameters
    ----------
    n_features : int    Number of input features  (default: 77)
    n_classes  : int    Number of output classes  (default: 15)
    dropout1   : float  Dropout after first hidden layer (default: 0.3)
    dropout2   : float  Dropout after second hidden layer (default: 0.2)
    """

    def __init__(
        self,
        n_features: int = 77,
        n_classes: int = 15,
        dropout1: float = 0.3,
        dropout2: float = 0.2,
    ) -> None:
        super().__init__()

        self.net = nn.Sequential(
            # Block 1
            nn.Linear(n_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout1),

            # Block 2
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout2),

            # Block 3
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),

            # Output
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict(self, X: np.ndarray, device: str = "cpu") -> np.ndarray:
        """
        Predict class labels for a numpy array.
        Compatible with sklearn-style interface for evaluation.
        """
        self.eval()
        self.to(device)
        with torch.no_grad():
            tensor = torch.tensor(X, dtype=torch.float32).to(device)
            logits = self.forward(tensor)
            preds = logits.argmax(dim=1).cpu().numpy()
        return preds

    def predict_proba(self, X: np.ndarray, device: str = "cpu") -> np.ndarray:
        """Return softmax probabilities."""
        self.eval()
        self.to(device)
        with torch.no_grad():
            tensor = torch.tensor(X, dtype=torch.float32).to(device)
            logits = self.forward(tensor)
            proba = F.softmax(logits, dim=1).cpu().numpy()
        return proba


def get_model_weights(model: IDSNet) -> List[np.ndarray]:
    """
    Extract model parameters as a list of numpy arrays.
    This is the format Flower uses for weight exchange.
    """
    return [val.cpu().numpy() for val in model.state_dict().values()]


def set_model_weights(model: IDSNet, weights: List[np.ndarray]) -> None:
    """
    Load a list of numpy arrays back into the model's state dict.
    Called on the client after receiving aggregated weights from server.
    """
    params_dict = zip(model.state_dict().keys(), weights)
    state_dict = {k: torch.tensor(v) for k, v in params_dict}
    model.load_state_dict(state_dict, strict=True)
