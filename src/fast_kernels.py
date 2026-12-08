"""Compiled (Numba) kernels: power step, per-block local PageRank, block graph, MC walkers."""

from __future__ import annotations

import numpy as np
from numba import njit, prange

# Graph storage (compressed sparse rows of index arrays):
#   in-links   pages linking to page i:   in_src[in_ptr[i]:in_ptr[i + 1]]
#   out-links  pages page i links to:     out_dst[out_ptr[i]:out_ptr[i + 1]]
# Block kernels expect block-sorted pages: block b is pages block_start[b]:block_start[b + 1].


@njit(parallel=True, cache=True)
def power_step(in_ptr, in_src, inv_out_degree, is_dangling, alpha, ranks, new_ranks, sent):
    """One PageRank power step ranks -> new_ranks (all buffers supplied by the caller)."""
    n_pages = ranks.size
    dangling_mass = 0.0
    for page in prange(n_pages):
        sent[page] = ranks[page] * inv_out_degree[page]  # share sent along each out-link
        if is_dangling[page]:
            dangling_mass += ranks[page]  # parallel sum (reduction) across threads
    # dangling mass and teleport mass are spread uniformly over all pages
    spread = (alpha * dangling_mass + (1.0 - alpha)) / n_pages
    for page in prange(n_pages):
        received = 0.0
        for k in range(in_ptr[page], in_ptr[page + 1]):
            received += sent[in_src[k]]  # pull rank from each page linking here
        new_ranks[page] = alpha * received + spread


@njit(parallel=True, cache=True)
def local_pagerank_per_block(in_ptr, in_src, inv_out_degree, is_dangling, block_start, alpha,
                             tol, max_iter, local_ranks, iterations):
    """Local PageRank of each block on its own links (in-link arrays hold only links inside a
    block); each block stops at its own tolerance."""
    n_blocks = block_start.size - 1
    for block in prange(n_blocks):  # blocks are independent, so run them in parallel
        first = block_start[block]
        size = block_start[block + 1] - first
        ranks = np.full(size, 1.0 / size)  # uniform start within the block
        new_ranks = np.empty(size)
        sent = np.empty(size)
        it = 0
        while it < max_iter:
            dangling_mass = 0.0
            for i in range(size):
                sent[i] = ranks[i] * inv_out_degree[first + i]
                if is_dangling[first + i]:
                    dangling_mass += ranks[i]
            spread = (alpha * dangling_mass + (1.0 - alpha)) / size  # stays inside the block
            step_size = 0.0
            for i in range(size):
                received = 0.0
                for k in range(in_ptr[first + i], in_ptr[first + i + 1]):
                    received += sent[in_src[k] - first]  # source's index within the block
                new_ranks[i] = alpha * received + spread
                step_size += abs(new_ranks[i] - ranks[i])
            ranks, new_ranks = new_ranks, ranks  # swap buffers instead of copying
            it += 1
            if step_size / (1.0 - alpha) < tol:  # guaranteed L1 error bound for this block
                break
        for i in range(size):
            local_ranks[first + i] = ranks[i]  # write back into the full-length vector
        iterations[block] = it


@njit(parallel=True, cache=True)
def block_graph(out_ptr, out_dst, inv_out_degree, is_dangling, block_start, block_of,
                local_ranks):
    """Dense block graph: weight[I, J] = links from block I to block J, each weighted by the
    local rank of the linking page / its out-degree; plus each block's dangling weight."""
    n_blocks = block_start.size - 1
    weight = np.zeros((n_blocks, n_blocks))
    dangling_weight = np.zeros(n_blocks)
    for block in prange(n_blocks):  # each block writes only its own row: race-free
        for page in range(block_start[block], block_start[block + 1]):
            if is_dangling[page]:
                dangling_weight[block] += local_ranks[page]
            per_link = local_ranks[page] * inv_out_degree[page]
            for k in range(out_ptr[page], out_ptr[page + 1]):
                weight[block, block_of[out_dst[k]]] += per_link  # credit the target's block
    return weight, dangling_weight


@njit(cache=True)
def walk_one_at_a_time(out_ptr, out_dst, out_degree, start_pages, weights, alpha, seed):
    """Monte Carlo walks, each walked to its end before the next starts (in the given order);
    returns the weighted visit count per page and the number of link steps taken."""
    np.random.seed(seed)
    n_pages = out_degree.size
    visits = np.zeros(n_pages)
    link_steps = 0
    for walker in range(start_pages.size):
        page = start_pages[walker]
        weight = weights[walker]
        while True:
            visits[page] += weight  # every page on the walk counts as a visit
            if np.random.random() >= alpha:  # walk ends (teleport)
                break
            if out_degree[page] == 0:
                page = np.random.randint(0, n_pages)  # no out-links: jump to a random page
            else:  # follow a random out-link
                page = out_dst[out_ptr[page] + int(np.random.random() * out_degree[page])]
            link_steps += 1
    return visits, link_steps


@njit(cache=True)
def walk_grouped_by_block(out_ptr, out_dst, out_degree, block_of, start_pages, weights, alpha,
                          seed):
    """Monte Carlo walks advanced only while they stay in their current block; walkers that
    leave are set aside and regrouped by block for the next round (start_pages sorted by block)."""
    np.random.seed(seed)
    n_pages = out_degree.size
    visits = np.zeros(n_pages)
    link_steps = 0
    queue_pages = start_pages.copy()  # walkers to advance this round
    queue_weights = weights.copy()
    rounds = 0
    while queue_pages.size > 0:
        rounds += 1
        left_pages = np.empty(queue_pages.size, dtype=queue_pages.dtype)  # walkers that leave
        left_weights = np.empty(queue_pages.size)
        n_left = 0
        for walker in range(queue_pages.size):
            page = queue_pages[walker]
            weight = queue_weights[walker]
            block = block_of[page]
            while True:
                visits[page] += weight
                if np.random.random() >= alpha:  # walk ends (teleport)
                    break
                if out_degree[page] == 0:
                    next_page = np.random.randint(0, n_pages)
                else:
                    next_page = out_dst[out_ptr[page] + int(np.random.random() * out_degree[page])]
                link_steps += 1
                if block_of[next_page] != block:  # left the block: continue next round
                    left_pages[n_left] = next_page
                    left_weights[n_left] = weight
                    n_left += 1
                    break
                page = next_page
        by_block = np.argsort(block_of[left_pages[:n_left]], kind="mergesort")  # regroup by block
        queue_pages = left_pages[:n_left][by_block]
        queue_weights = left_weights[:n_left][by_block]
    return visits, link_steps, rounds


def systematic_starts(source, n_walks, rng):
    """Start pages (sorted) and signed weights for n_walks walks drawn from |source|, by
    systematic sampling (each page gets floor or ceil of n_walks * its share)."""
    n_pages = source.size
    total = np.abs(source).sum()
    cumulative = np.cumsum(np.abs(source)) / total  # CDF of |source| over pages
    edges = np.floor(n_walks * cumulative + rng.random()).astype(np.int64)  # one random offset
    walks_per_page = np.diff(np.concatenate(([0], edges)))  # walks starting at each page
    walks_per_page[-1] += n_walks - walks_per_page.sum()  # guard against rounding at the end
    start_pages = np.repeat(np.arange(n_pages, dtype=np.int64), walks_per_page)
    # each walk carries total / n_walks of mass, signed like the source at its start page
    return start_pages, np.sign(source[start_pages]) * total / n_walks
