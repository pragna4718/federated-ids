"""
clients/fl_client.py
====================
Phase 8 — Federated Learning Client

Implements a Flower NumPyClient that:
  1. Receives the global model weights from the server.
  2. Trains the model locally on its own private dataset for `local_epochs`.
  3. Returns updated weights + local metrics to the server.

The client never sends raw data — only model parameter arrays.

Author: Federated-IDS Project – Phase 8
"""

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ── project root on path ──────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import flwr as fl
from flwr.common import NDArrays, Scalar

from models.ids_net import IDSNet, get_model_weights, set_model_weights
from evaluation.metrics import compute_metrics


class IDSClient(fl.client.NumPyClient):
    """
    Flower NumPyClient for the IDS federated learning experiment.

    Each client holds its own private dataset and a local copy of the
    IDSNet model. Weights are exchanged with the server via Flower's
    NumPyClient interface (list of numpy arrays).

    Parameters
    ----------
    client_id : int
        Identifier for this client (0–4).
    data_dir : str
        Path to directory containing X_train.npy, y_train.npy, y_train_binary.npy.
    n_features : int
        Number of input features (default 77).
    n_classes : int
        Number of output classes (default 15).
    class_names : list
        Ordered list of class name strings.
    class_weights : dict
        {class_idx: weight} for weighted loss.
    local_epochs : int
        Number of epochs of local SGD per FL round.
    batch_size : int
        Mini-batch size for local training.
    lr : float
        Learning rate for local optimiser.
    device : str
        'cpu' or 'cuda'.
    """

    def __init__(
        self,
        client_id: int,
        data_dir: str,
        n_features: int = 77,
        n_classes: int = 15,
        class_names: List[str] = None,
        class_weights: Dict[int, float] = None,
        local_epochs: int = 3,
        batch_size: int = 512,
        lr: float = 1e-3,
        device: str = "cpu",
    ) -> None:
        self.client_id   = client_id
        self.n_features  = n_features
        self.n_classes   = n_classes
        self.class_names = class_names or [str(i) for i in range(n_classes)]
        self.local_epochs = local_epochs
        self.batch_size  = batch_size
        self.lr          = lr
        self.device      = torch.device(device)

        # ── Load private dataset ──────────────────────────────────────────────
        data_path = Path(data_dir)
        X = np.load(data_path / "X_train.npy")
        y = np.load(data_path / "y_train.npy")

        self.X_tensor = torch.tensor(X, dtype=torch.float32)
        self.y_tensor = torch.tensor(y, dtype=torch.long)
        self.n_samples = len(X)
        self.y_numpy   = y   # kept for metric computation

        # ── DataLoader ────────────────────────────────────────────────────────
        dataset = TensorDataset(self.X_tensor, self.y_tensor)
        self.loader = DataLoader(
            dataset, batch_size=batch_size, shuffle=True,
            num_workers=0, drop_last=False,
        )

        # ── Build local model ─────────────────────────────────────────────────
        self.model = IDSNet(n_features=n_features, n_classes=n_classes).to(self.device)

        # ── Class-weighted loss ───────────────────────────────────────────────
        if class_weights:
            weight_vec = torch.zeros(n_classes, dtype=torch.float32)
            for k, w in class_weights.items():
                weight_vec[int(k)] = float(w)
            self.criterion = nn.CrossEntropyLoss(
                weight=weight_vec.to(self.device)
            )
        else:
            self.criterion = nn.CrossEntropyLoss()

        # ── Optimiser ─────────────────────────────────────────────────────────
        self.optimiser = torch.optim.Adam(self.model.parameters(), lr=lr)

        print(f"  [Client {client_id}] Loaded {self.n_samples:,} samples | "
              f"{local_epochs} local epochs | batch={batch_size}")

    # ──────────────────────────────────────────────────────────────────────────
    # Flower interface
    # ──────────────────────────────────────────────────────────────────────────

    def get_parameters(self, config: Dict) -> NDArrays:
        """Return the current local model weights as a list of numpy arrays."""
        return get_model_weights(self.model)

    def set_parameters(self, parameters: NDArrays) -> None:
        """Load the aggregated global weights into the local model."""
        set_model_weights(self.model, parameters)

    def fit(
        self, parameters: NDArrays, config: Dict
    ) -> Tuple[NDArrays, int, Dict[str, Scalar]]:
        """
        Load global weights, run local_epochs of training, return updated weights.

        Returns
        -------
        (parameters, n_samples, metrics_dict)
        """
        self.set_parameters(parameters)
        self.model.train()
        self.model.to(self.device)

        total_loss = 0.0
        total_correct = 0
        total_seen = 0

        local_epochs = int(config.get("local_epochs", self.local_epochs))

        for epoch in range(local_epochs):
            for X_batch, y_batch in self.loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                self.optimiser.zero_grad()
                logits = self.model(X_batch)
                loss   = self.criterion(logits, y_batch)
                loss.backward()
                self.optimiser.step()

                total_loss    += loss.item() * len(X_batch)
                total_correct += (logits.argmax(dim=1) == y_batch).sum().item()
                total_seen    += len(X_batch)

        avg_loss = total_loss / max(total_seen, 1)
        avg_acc  = total_correct / max(total_seen, 1)

        print(f"    [Client {self.client_id}] fit complete: "
              f"loss={avg_loss:.4f}  acc={avg_acc:.4f}  "
              f"samples={self.n_samples:,}")

        return (
            get_model_weights(self.model),
            self.n_samples,
            {"loss": avg_loss, "accuracy": avg_acc, "client_id": float(self.client_id)},
        )

    def evaluate(
        self, parameters: NDArrays, config: Dict
    ) -> Tuple[float, int, Dict[str, Scalar]]:
        """
        Load global weights and evaluate on local training data.

        Returns
        -------
        (loss, n_samples, metrics_dict)
        """
        self.set_parameters(parameters)
        self.model.eval()
        self.model.to(self.device)

        total_loss = 0.0
        all_preds  = []

        with torch.no_grad():
            for X_batch, y_batch in self.loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                logits  = self.model(X_batch)
                loss    = self.criterion(logits, y_batch)
                total_loss += loss.item() * len(X_batch)
                all_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())

        avg_loss = total_loss / max(self.n_samples, 1)
        y_pred   = np.array(all_preds, dtype=np.int32)

        metrics = compute_metrics(
            self.y_numpy, y_pred, self.class_names,
            label=f"Client {self.client_id} local eval",
        )

        return (
            avg_loss,
            self.n_samples,
            {
                "accuracy":        metrics["accuracy"],
                "f1_macro":        metrics["f1_macro"],
                "precision_macro": metrics["precision_macro"],
                "recall_macro":    metrics["recall_macro"],
                "fpr_macro":       metrics["fpr_macro"],
                "fnr_macro":       metrics["fnr_macro"],
                "client_id":       float(self.client_id),
            },
        )


# ─────────────────────────────────────────────────────────────────────────────
# Client factory — used by the simulation orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def make_client_fn(
    data_root: str,
    n_features: int,
    n_classes: int,
    class_names: List[str],
    class_weights: Dict[int, float],
    local_epochs: int = 3,
    batch_size: int = 512,
    lr: float = 1e-3,
    device: str = "cpu",
):
    """
    Return a client_fn(cid: str) → IDSClient callable for flwr.simulation.
    """
    def client_fn(cid: str) -> IDSClient:
        client_id = int(cid)
        data_dir  = str(Path(data_root) / f"client_{client_id}")
        return IDSClient(
            client_id    = client_id,
            data_dir     = data_dir,
            n_features   = n_features,
            n_classes    = n_classes,
            class_names  = class_names,
            class_weights= class_weights,
            local_epochs = local_epochs,
            batch_size   = batch_size,
            lr           = lr,
            device       = device,
        )
    return client_fn
