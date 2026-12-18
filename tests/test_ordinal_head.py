"""E1: one-dimensional ordinal head (CORAL-style cumulative link) on frozen features."""
import numpy as np
import torch
import torch.nn.functional as F

from src.models.ordinal_head import (OrdinalProjectionHead, cumulative_targets, fit_head, grade_probs,
                                     predict_grades, sord_targets)
from src.utils.ordinal_metrics import compute_metrics

K = 5


def ordered_clusters(n_per=4, dim=16, noise=0.3, seed=0):
    """Features on a line in grade order plus noise; returns (z [N, D], y [N])."""
    g = torch.Generator().manual_seed(seed)
    axis = F.normalize(torch.randn(dim, generator=g), dim=0)
    y = torch.arange(K).repeat_interleave(n_per)
    z = y[:, None].float() * axis + noise * torch.randn(len(y), dim, generator=g)
    return F.normalize(z + 2.0 * torch.randn(dim, generator=g), dim=-1), y


def test_sord_targets_peak_at_label_and_sum_to_one():
    q = sord_targets(torch.tensor([0, 2, 4]), K)
    assert torch.allclose(q.sum(1), torch.ones(3))
    assert q.argmax(1).tolist() == [0, 2, 4]
    assert q[1, 1] == q[1, 3] and q[1, 1] > q[1, 0]          # symmetric, decreasing with distance


def test_cumulative_targets_of_one_hot():
    q = F.one_hot(torch.tensor([0, 3]), K).float()
    assert cumulative_targets(q).tolist() == [[0, 0, 0, 0], [1, 1, 1, 0]]


def test_cumulative_probabilities_never_increase_with_threshold():
    head = OrdinalProjectionHead(16, K)
    with torch.no_grad():
        head.deltas.copy_(torch.randn(K - 2))
    p = torch.sigmoid(head(torch.randn(50, 16)))
    assert (p[:, 1:] <= p[:, :-1] + 1e-7).all()


def test_grade_probs_are_a_distribution():
    head = OrdinalProjectionHead(16, K)
    probs = grade_probs(head(torch.randn(30, 16)))
    assert (probs >= 0).all() and torch.allclose(probs.sum(1), torch.ones(30), atol=1e-6)


def test_init_direction_is_the_extremes_axis():
    z, y = ordered_clusters()
    head = OrdinalProjectionHead.from_support(z, y, K)
    axis = F.normalize(z[y == 4].mean(0) - z[y == 0].mean(0), dim=0)
    assert torch.allclose(F.normalize(head.w.detach(), dim=0), axis, atol=1e-5)


def test_init_only_ranks_ordered_clusters():
    z, y = ordered_clusters(n_per=20, seed=1)
    head = OrdinalProjectionHead.from_support(z, y, K)
    m = compute_metrics(y.numpy(), predict_grades(head(z)).numpy(), grade_probs(head(z)).detach().numpy(), K)
    assert m["qwk"] > 0.8


def test_fit_separates_ordered_clusters():
    z_all, y_all = ordered_clusters(n_per=44)            # one draw: 4 per grade to train, 40 to test
    train = (torch.arange(len(y_all)) % 44) < 4
    z, y, zt, yt = z_all[train], y_all[train], z_all[~train], y_all[~train]
    head = fit_head(z, y, K, seed=0)
    m = compute_metrics(yt.numpy(), predict_grades(head(zt)).numpy(), grade_probs(head(zt)).detach().numpy(), K)
    assert m["qwk"] > 0.9


def test_fit_accepts_views_and_is_deterministic():
    z, y = ordered_clusters(n_per=2)
    views = torch.stack([z, F.normalize(z + 0.01, dim=-1)], dim=1)      # [N, V, D]
    a, b = fit_head(views, y, K, seed=3), fit_head(views, y, K, seed=3)
    assert torch.equal(a.w, b.w) and torch.equal(a.thresholds(), b.thresholds())
    assert np.isfinite(a.w.detach().numpy()).all()
