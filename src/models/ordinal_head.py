"""E1: a one-dimensional ordinal head on frozen image features.

One direction w and K-1 ordered thresholds (cumulative link, CORAL-style):
    P(y > j | z) = sigmoid(w^T z - theta_j),   theta_1 < ... < theta_{K-1}.
Every prediction is a threshold on a single score, so a 0 <-> 4 confusion needs a very large
score error: the confusion matrix is ordinal by construction. About D + K - 1 parameters.

Initialisation ("init only", no training): w along the extremes axis, mean(highest grade) -
mean(lowest grade) of the support, scaled so the support scores have unit std; thresholds at
the midpoints between consecutive class means of the score. Training: soft ordinal targets
(SORD) turned into cumulative targets, binary cross-entropy, full batch, fixed number of Adam
steps, last step reported (Protocol A: no validation).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sord_targets(y: torch.Tensor, num_ranks: int, alpha: float = 1.0) -> torch.Tensor:
    """SORD soft labels: softmax over grades of -alpha * (c - y)^2. [N] -> [N, K]."""
    c = torch.arange(num_ranks, device=y.device, dtype=torch.float32)
    return torch.softmax(-alpha * (c[None, :] - y[:, None].float()) ** 2, dim=1)


def cumulative_targets(q: torch.Tensor) -> torch.Tensor:
    """P(y > j) = sum_{c > j} q_c for j = 0 .. K-2. [N, K] -> [N, K-1]."""
    return q.flip(1).cumsum(1).flip(1)[:, 1:]


def grade_probs(cum_logits: torch.Tensor) -> torch.Tensor:
    """Grade probabilities p_c = P(y > c-1) - P(y > c) from cumulative logits. [N, K-1] -> [N, K]."""
    p = torch.sigmoid(cum_logits)
    ones, zeros = torch.ones_like(p[:, :1]), torch.zeros_like(p[:, :1])
    probs = (torch.cat([ones, p], 1) - torch.cat([p, zeros], 1)).clamp_min(0)
    return probs / probs.sum(1, keepdim=True)


def predict_grades(cum_logits: torch.Tensor) -> torch.Tensor:
    """Predicted grade = number of thresholds passed (P(y > j) > 0.5)."""
    return (cum_logits > 0).sum(1)


class OrdinalProjectionHead(nn.Module):
    """Score s = w^T z; cumulative logits s - theta_j with theta strictly increasing."""

    def __init__(self, dim: int, num_ranks: int):
        super().__init__()
        self.num_ranks = num_ranks
        self.w = nn.Parameter(torch.zeros(dim))
        self.theta0 = nn.Parameter(torch.zeros(()))
        self.deltas = nn.Parameter(torch.zeros(num_ranks - 2))   # gaps: softplus(delta) > 0

    def thresholds(self) -> torch.Tensor:
        gaps = F.softplus(self.deltas)
        return torch.cat([self.theta0[None], self.theta0 + gaps.cumsum(0)])

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return (z @ self.w)[:, None] - self.thresholds()[None, :]

    @classmethod
    def from_support(cls, z: torch.Tensor, y: torch.Tensor, num_ranks: int) -> "OrdinalProjectionHead":
        """Extremes-axis direction and midpoint thresholds from support features [N, D] and labels [N]."""
        z, y = z.float(), y.long()
        head = cls(z.shape[1], num_ranks)
        present = sorted(int(c) for c in y.unique())
        lo, hi = present[0], present[-1]
        axis = z[y == hi].mean(0) - z[y == lo].mean(0)
        if hi == lo or axis.norm() == 0:
            axis = torch.ones(z.shape[1]) / z.shape[1] ** 0.5
        w = F.normalize(axis, dim=0)
        s = z @ w
        scale = 1.0 / s.std().clamp_min(1e-6) if len(s) > 1 else 1.0
        w, s = w * scale, s * scale
        # class means of the score, missing grades interpolated, then made strictly increasing
        known = torch.tensor(present, dtype=torch.float32)
        means = torch.stack([s[y == c].mean() for c in present])
        grid = torch.arange(num_ranks, dtype=torch.float32)
        m = torch.from_numpy(np.interp(grid.numpy(), known.numpy(), means.detach().numpy())).float()
        m = torch.cummax(m, 0).values + 1e-3 * grid          # monotone even if the axis is noisy
        mids = (m[1:] + m[:-1]) / 2
        gaps = (mids[1:] - mids[:-1]).clamp_min(1e-3)
        with torch.no_grad():
            head.w.copy_(w)
            head.theta0.copy_(mids[0])
            head.deltas.copy_(torch.log(torch.expm1(gaps)))   # inverse softplus
        return head


def fit_head(z: torch.Tensor, y: torch.Tensor, num_ranks: int, steps: int = 300, lr: float = 1e-2,
             weight_decay: float = 1e-3, alpha: float = 1.0, seed: int = 0) -> OrdinalProjectionHead:
    """Initialise on the support, then train with SORD cumulative targets for a fixed number of
    full-batch Adam steps; the last step is returned (no validation).

    z: [N, D] or [N, V, D] (V augmented views per image; every view gets the image's label).
    weight_decay: strength of an L2 pull of w back to its initial (extremes-axis) value.
    """
    torch.manual_seed(seed)
    z, y = z.float(), y.long()
    if z.dim() == 3:
        head = OrdinalProjectionHead.from_support(z.mean(1), y, num_ranks)
        y = y.repeat_interleave(z.shape[1])
        z = z.reshape(-1, z.shape[-1])
    else:
        head = OrdinalProjectionHead.from_support(z, y, num_ranks)
    target = cumulative_targets(sord_targets(y, num_ranks, alpha))
    w0 = head.w.detach().clone()
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(head(z), target) + weight_decay * (head.w - w0).pow(2).sum()
        loss.backward()
        opt.step()
    return head
