"""
server/fl_server.py
===================
Phase 9 — Federated Learning Server

Implements a custom FedAvg strategy that:
  - Aggregates client model updates using weighted averaging.
  - Evaluates the global model on the held-out test set after every round.
  - Logs per-round metrics (accuracy, F1, FPR, FNR, loss).
  - Saves the best global model checkpoint.

FedAvg aggregation:
  w_global = Σ(n_i / N_total) × w_i
  where n_i is client i's sample count and N_total = Σn_i.

This implements the standard McMahan et al. (2017) FedAvg algorithm.

Author: Federated-IDS Project – Phase 9
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import flwr as fl
from flwr.common import (
    FitRes,
    MetricsAggregationFn,
    NDArrays,
    Parameters,
    Scalar,
    ndarrays_to_parameters,
    parameters_to_ndarrays,
)
from flwr.server.client_proxy import ClientProxy
from flwr.server.strategy import FedAvg

from models.ids_net import IDSNet, set_model_weights
from evaluation.metrics import compute_metrics, print_metrics_summary, save_metrics


class IDSFedAvgStrategy(FedAvg):
    """
    Custom FedAvg strategy with:
      - Global model evaluation on test set after each round.
      - Per-round metric logging.
      - Best-model checkpointing.

    Parameters
    ----------
    global_model : IDSNet
        Shared reference to the global model.
    X_test, y_test : np.ndarray
        Held-out test set (never sent to clients).
    class_names : list
        Ordered class name strings.
    results_dir : str
        Directory to save per-round metrics and model checkpoints.
    **kwargs
        Passed to FedAvg (fraction_fit, min_fit_clients, etc.)
    """

    def __init__(
        self,
        global_model: IDSNet,
        X_test: np.ndarray,
        y_test: np.ndarray,
        class_names: List[str],
        results_dir: str,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.global_model  = global_model
        self.X_test        = X_test
        self.y_test        = y_test
        self.class_names   = class_names
        self.results_dir   = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)

        self.round_metrics: List[Dict] = []
        self.best_f1       = -1.0
        self.best_round    = -1

    # ──────────────────────────────────────────────────────────────────────────
    # After aggregation: evaluate global model on test set
    # ──────────────────────────────────────────────────────────────────────────

    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[ClientProxy, FitRes]],
        failures,
    ):
        """
        Standard FedAvg aggregation, then evaluate global model on test set.
        """
        # Call parent FedAvg aggregation
        aggregated = super().aggregate_fit(server_round, results, failures)
        if aggregated is None:
            return aggregated

        agg_parameters, agg_metrics = aggregated

        # Load aggregated weights into global model
        weights = parameters_to_ndarrays(agg_parameters)
        set_model_weights(self.global_model, weights)

        # Evaluate on test set
        print(f"\n  [Server] Round {server_round} — evaluating global model on test set ...")
        t0 = time.perf_counter()
        y_pred = self.global_model.predict(self.X_test)
        inf_time = time.perf_counter() - t0

        metrics = compute_metrics(
            self.y_test, y_pred, self.class_names,
            label=f"Global Model – Round {server_round}",
        )
        metrics["round"]            = server_round
        metrics["inference_time_s"] = round(inf_time, 4)

        print_metrics_summary(metrics)

        # Track best model
        if metrics["f1_macro"] > self.best_f1:
            self.best_f1    = metrics["f1_macro"]
            self.best_round = server_round
            self._save_checkpoint(weights, server_round, metrics)
            print(f"  ⭐ New best F1={self.best_f1:.4f} at round {server_round}")

        self.round_metrics.append({
            "round":          server_round,
            "accuracy":       metrics["accuracy"],
            "f1_macro":       metrics["f1_macro"],
            "f1_weighted":    metrics["f1_weighted"],
            "precision_macro":metrics["precision_macro"],
            "recall_macro":   metrics["recall_macro"],
            "fpr_macro":      metrics["fpr_macro"],
            "fnr_macro":      metrics["fnr_macro"],
            "inference_time_s": metrics["inference_time_s"],
        })

        # Save full round metrics
        save_metrics(metrics, str(self.results_dir / f"round_{server_round:02d}_metrics.json"))

        return agg_parameters, agg_metrics

    def _save_checkpoint(self, weights: NDArrays, rnd: int, metrics: Dict) -> None:
        """Save best model weights and its metrics."""
        ckpt_path = self.results_dir / "best_global_model.pt"
        set_model_weights(self.global_model, weights)
        torch.save(self.global_model.state_dict(), ckpt_path)
        save_metrics(metrics, str(self.results_dir / "best_global_model_metrics.json"))
        print(f"  💾 Checkpoint saved → {ckpt_path}")

    def get_round_summary(self) -> List[Dict]:
        return self.round_metrics
