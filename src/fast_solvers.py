"""Timed PageRank solvers on the block-sorted cnr-2000 graph: power iteration curves, the
BlockRank estimate x0, and Monte Carlo sweeps. Errors are computed outside the timed regions."""

from __future__ import annotations

import os

# numpy's default BLAS threading makes small dense solves ~100x slower on this machine
# (and competes with Numba's threads), so cap it before numpy is imported
for _var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "4")

import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
import fast_kernels as fk  # noqa: E402
from blocks import load_blocks  # noqa: E402
from datasets import load_dataset  # noqa: E402
from power_method import pagerank_power, transition_matrix  # noqa: E402

ALPHA = 0.85
LOCAL_TOL = 1e-1  # local PageRank: each block to its own error bound (as in the paper)
MC_SEEDS = 3  # independent repeats per walk count
WALK_COUNTS = np.unique(np.logspace(4, 7, 7).astype(int))  # default Monte Carlo sweep


def block_sort(A, block_of, true_ranks):
    """Renumber pages so each block's pages are contiguous (original order kept inside a block)."""
    order = np.argsort(block_of, kind="stable")  # new page r is old page order[r]
    A_sorted = A[order][:, order].tocsr()  # permute rows and columns together
    A_sorted.sort_indices()
    return A_sorted, block_of[order], true_ranks[order]


def index_arrays(A, block_of):
    """Everything the kernels need, as plain arrays (32-bit link indices, as for webbase)."""
    n_pages = A.shape[0]
    n_blocks = int(block_of.max()) + 1
    links = A.tocoo()
    inside = block_of[links.row] == block_of[links.col]  # links within a block
    A_local = sp.csr_matrix((np.ones(int(inside.sum())), (links.row[inside], links.col[inside])),
                            shape=(n_pages, n_pages))
    out_degree, local_out_degree = np.diff(A.indptr), np.diff(A_local.indptr)
    A_in, A_local_in = A.T.tocsr(), A_local.T.tocsr()  # transposes give the in-link lists
    A_in.sort_indices()
    A_local_in.sort_indices()

    def inverse(degree):  # 1/degree, and 0 for pages with no out-links
        return np.divide(1.0, degree, out=np.zeros(n_pages), where=degree > 0)

    # first page of each block (pages are already block-sorted), plus the end
    block_start = np.searchsorted(block_of, np.arange(n_blocks + 1)).astype(np.int64)
    return {
        "n_pages": n_pages, "n_blocks": n_blocks, "n_links": A.nnz,
        "block_of": block_of.astype(np.int64), "block_start": block_start,
        "block_teleport": np.diff(block_start) / n_pages,  # block's share of uniform teleport
        "out_ptr": A.indptr.astype(np.int64), "out_dst": A.indices.astype(np.int32),
        "in_ptr": A_in.indptr.astype(np.int64), "in_src": A_in.indices.astype(np.int32),
        "local_in_ptr": A_local_in.indptr.astype(np.int64),
        "local_in_src": A_local_in.indices.astype(np.int32),
        "out_degree": out_degree.astype(np.int64), "inv_out_degree": inverse(out_degree),
        "is_dangling": out_degree == 0,
        "inv_local_out_degree": inverse(local_out_degree),
        "is_local_dangling": local_out_degree == 0,
    }


def setup(dataset, alpha):
    """Block-sorted graph arrays and the true PageRank (untimed preprocessing)."""
    A, label = load_dataset(dataset)
    block_of = load_blocks(name=dataset)
    P, dangling = transition_matrix(A)
    # reference solution, far more accurate than any target used
    true_ranks, _ = pagerank_power(P, dangling, alpha=alpha, tol=1e-13, max_iter=100_000)
    A_sorted, block_of_sorted, true_ranks_sorted = block_sort(A, block_of, true_ranks)
    return label, true_ranks_sorted, index_arrays(A_sorted, block_of_sorted)


def l1_error(ranks, true_ranks):
    return np.abs(ranks / ranks.sum() - true_ranks).sum()  # normalise, then L1 distance


def power_curves(graph, true_ranks, alpha, starts, target=1e-10, max_steps=20_000, repeats=5):
    """Power iteration from each start vector (None = uniform), timed interleaved so drifts in
    machine speed hit all curves alike. Returns name -> (seconds, L1 error) after each step."""
    step_args = (graph["in_ptr"], graph["in_src"], graph["inv_out_degree"],
                 graph["is_dangling"], alpha)
    n_pages = graph["n_pages"]
    new_ranks, sent = np.empty(n_pages), np.empty(n_pages)
    start_vectors = {name: (np.full(n_pages, 1.0 / n_pages) if v is None else v / v.sum())
                     for name, v in starts.items()}

    # error curves, from one untimed run per start
    errors = {}
    for name, start in start_vectors.items():
        ranks = start.copy()
        curve = [l1_error(ranks, true_ranks)]
        while curve[-1] >= target and len(curve) <= max_steps:
            fk.power_step(*step_args, ranks, new_ranks, sent)
            ranks, new_ranks = new_ranks, ranks  # swap buffers
            curve.append(l1_error(ranks, true_ranks))
        errors[name] = np.array(curve)

    # timing: every repeat runs every curve, alternating which goes first
    fk.power_step(*step_args, start_vectors[next(iter(starts))].copy(), new_ranks, sent)  # warm-up
    step_times = {name: [] for name in start_vectors}
    names = list(start_vectors)
    for rep in range(repeats):
        for name in (names if rep % 2 == 0 else names[::-1]):
            ranks = start_vectors[name].copy()
            seconds = np.empty(errors[name].size - 1)
            for i in range(seconds.size):
                t = time.perf_counter()
                fk.power_step(*step_args, ranks, new_ranks, sent)
                seconds[i] = time.perf_counter() - t  # each step timed on its own
                ranks, new_ranks = new_ranks, ranks
            step_times[name].append(seconds)
    # each step's time is the fastest over the repeats
    return {name: (np.concatenate([[0.0], np.cumsum(np.min(step_times[name], axis=0))]),
                   errors[name]) for name in start_vectors}


def block_solve(weight, dangling_weight, teleport, alpha):
    """PageRank of the small block graph by a direct dense solve."""
    n_blocks = teleport.size
    # (I - alpha (W^T + teleport dangling^T)) x = (1 - alpha) teleport
    system = np.eye(n_blocks) - alpha * (weight.T + np.outer(teleport, dangling_weight))
    block_ranks = np.linalg.solve(system, (1 - alpha) * teleport)
    return block_ranks / block_ranks.sum()


def blockrank_x0(graph):
    """BlockRank estimate x0 = block PageRank x local PageRank, and its work in link traversals."""
    local_ranks = np.empty(graph["n_pages"])
    iterations = np.zeros(graph["n_blocks"], dtype=np.int64)
    fk.local_pagerank_per_block(graph["local_in_ptr"], graph["local_in_src"],
                                graph["inv_local_out_degree"], graph["is_local_dangling"],
                                graph["block_start"], ALPHA, LOCAL_TOL, 100_000, local_ranks,
                                iterations)
    weight, dangling_weight = fk.block_graph(graph["out_ptr"], graph["out_dst"],
                                             graph["inv_out_degree"], graph["is_dangling"],
                                             graph["block_start"], graph["block_of"], local_ranks)
    block_ranks = block_solve(weight, dangling_weight, graph["block_teleport"], ALPHA)
    x0 = block_ranks[graph["block_of"]] * local_ranks  # block's rank x rank within block
    local_links_per_block = np.diff(graph["local_in_ptr"][graph["block_start"]])  # per sweep
    work = int(iterations @ local_links_per_block) + graph["n_links"]  # local sweeps + block graph
    return x0 / x0.sum(), work


def timed_x0(graph, repeats=5):
    """x0, its work, and its best-of-`repeats` wall-clock time."""
    blockrank_x0(graph)  # warm-up
    best = np.inf
    for _ in range(repeats):
        t = time.perf_counter()
        x0, work = blockrank_x0(graph)
        best = min(best, time.perf_counter() - t)
    return x0, work, best


def mc_run(graph, true_ranks, n_walks, seed, x0=None):
    """One Monte Carlo estimate (plain, or correcting x0): seconds, L1 error, work."""
    n_pages = graph["n_pages"]
    t = time.perf_counter()
    work = 0
    if x0 is None:  # plain MC: walks start from the teleport distribution
        source = np.full(n_pages, (1 - ALPHA) / n_pages)
    else:  # BlockRank + MC: walks start from the residual of x0 (one power step's change)
        sent = x0 * graph["inv_out_degree"]  # one power step from x0, pushed along out-links
        received = np.bincount(graph["out_dst"], weights=np.repeat(sent, graph["out_degree"]),
                               minlength=n_pages)
        received += x0[graph["is_dangling"]].sum() / n_pages  # dangling rank spread uniformly
        source = (1 - ALPHA) / n_pages - x0 + ALPHA * received
        work += graph["n_links"]
    start_pages, weights = fk.systematic_starts(source, n_walks, np.random.default_rng(seed))
    visits, link_steps = fk.walk_one_at_a_time(graph["out_ptr"], graph["out_dst"],
                                               graph["out_degree"], start_pages, weights, ALPHA,
                                               seed)
    estimate = visits if x0 is None else x0 + visits  # walks estimate the correction to x0
    estimate = estimate / estimate.sum()
    return time.perf_counter() - t, np.abs(estimate - true_ranks).sum(), work + link_steps


def mc_curve(graph, true_ranks, x0=None, walk_counts=None):
    """Monte Carlo over a sweep of walk counts: mean seconds, work, L1 error and its standard
    error over MC_SEEDS seeds."""
    walk_counts = WALK_COUNTS if walk_counts is None else walk_counts
    shape = (MC_SEEDS, len(walk_counts))
    seconds, errors, work = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for seed in range(MC_SEEDS):
        for j, n_walks in enumerate(walk_counts):
            seconds[seed, j], errors[seed, j], work[seed, j] = mc_run(
                graph, true_ranks, int(n_walks), 1000 * seed + j, x0)
    std_error = errors.std(0, ddof=1) / np.sqrt(MC_SEEDS)  # standard error of the mean
    return seconds.mean(0), work.mean(0), errors.mean(0), std_error
