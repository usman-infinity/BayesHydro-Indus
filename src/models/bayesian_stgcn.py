"""Directed graph convolution and an MC-dropout hydro-risk STGCN."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DirectedGraphConv(nn.Module):
    """Aggregate directed neighbors, then apply a learned linear projection.

    ``adjacency[target, source]`` is the weight of the directed edge
    ``source -> target``. Self-loops are added and each target row is
    normalized before aggregation.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError("feature dimensions must be positive")
        self.linear = nn.Linear(in_features, out_features)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if x.ndim < 2:
            raise ValueError("x must have node and feature dimensions")
        node_count = x.shape[-2]
        if adjacency.ndim != 2 or adjacency.shape != (node_count, node_count):
            raise ValueError("adjacency must be a square matrix matching x's nodes")
        if adjacency.device != x.device:
            raise ValueError("x and adjacency must be on the same device")

        adjacency = adjacency.to(dtype=x.dtype)
        adjacency = adjacency + torch.eye(node_count, dtype=x.dtype, device=x.device)
        normalized = adjacency / adjacency.sum(dim=-1, keepdim=True).clamp_min(
            torch.finfo(x.dtype).eps
        )
        aggregated = torch.einsum("ij,...jf->...if", normalized, x)
        return self.linear(aggregated)


class BayesianHydroSTGCN(nn.Module):
    """Graph convolution + per-node GRU with Monte Carlo dropout.

    Inputs have shape ``(batch, time, nodes, features)``. The model returns
    logits of shape ``(batch, nodes, output_features)``; apply a sigmoid or
    softmax as appropriate for the downstream task.
    """

    def __init__(
        self,
        input_features: int,
        graph_features: int = 32,
        hidden_size: int = 64,
        output_features: int = 1,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        self.graph_conv = DirectedGraphConv(input_features, graph_features)
        self.gru = nn.GRU(graph_features, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.output = nn.Linear(hidden_size, output_features)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError("x must have shape (batch, time, nodes, features)")
        batch, time_steps, nodes, _ = x.shape
        graph_features = F.relu(self.graph_conv(x, adjacency))
        node_sequences = graph_features.permute(0, 2, 1, 3).reshape(
            batch * nodes, time_steps, -1
        )
        sequence, _ = self.gru(node_sequences)
        final_state = self.dropout(sequence[:, -1, :])
        return self.output(final_state).reshape(batch, nodes, -1)

    def predict_with_uncertainty(
        self,
        x: torch.Tensor,
        adjacency: torch.Tensor,
        num_samples: int = 50,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return mean and population standard deviation over stochastic passes."""
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")

        module_states = {module: module.training for module in self.modules()}
        try:
            self.eval()
            for module in self.modules():
                if isinstance(module, nn.Dropout):
                    module.train()
            with torch.no_grad():
                predictions = torch.stack(
                    [self(x, adjacency) for _ in range(num_samples)], dim=0
                )
            return predictions.mean(dim=0), predictions.std(dim=0, unbiased=False)
        finally:
            for module, training in module_states.items():
                module.training = training
