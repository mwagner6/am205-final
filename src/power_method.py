"""Reference PageRank by power iteration with a guaranteed L1 stopping rule: each step shrinks
the error by alpha, so ||x_k - x*||_1 <= ||x_{k+1} - x_k||_1 / (1 - alpha)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def pagerank_power(P, dangling, alpha=0.85, tol=1e-12, max_iter=10_000):
    """PageRank of the link matrix P (dangling: pages with no out-links), from the uniform
    vector until the guaranteed L1 error is below tol; returns ranks and the error bounds."""
    n_pages = P.shape[0]
    teleport = np.ones(n_pages) / n_pages  # where random jumps land (uniform)
    ranks = teleport.copy()
    is_dangling = np.asarray(dangling, float)
    P_transpose = P.T.tocsr()  # ranks <- P^T ranks is the product we repeat
    error_bounds = []
    for _ in range(max_iter):
        # mass that does not follow a link (teleport + dangling pages) is spread uniformly
        spread = alpha * (is_dangling @ ranks) + (1 - alpha) * ranks.sum()
        new_ranks = alpha * (P_transpose @ ranks) + spread * teleport
        step_size = np.abs(new_ranks - ranks).sum()  # L1 change in this step
        ranks = new_ranks
        error_bounds.append(step_size / (1 - alpha))  # guaranteed bound on the true L1 error
        if error_bounds[-1] < tol:
            break
    return ranks / ranks.sum(), error_bounds


def transition_matrix(A):
    """Row-stochastic link matrix (P[i, j] = 1/outdegree(i) if i links to j) and the
    dangling mask; dangling rows stay zero (the solver redistributes their mass)."""
    out_degree = np.asarray(A.sum(axis=1)).ravel()
    dangling = out_degree == 0
    inv_out_degree = np.zeros_like(out_degree)
    inv_out_degree[~dangling] = 1.0 / out_degree[~dangling]
    P = sp.diags(inv_out_degree) @ A  # scale row i by 1/outdegree(i)
    return P.tocsr(), dangling
