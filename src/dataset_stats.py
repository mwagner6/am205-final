"""Basic size and block statistics for cnr-2000 and webbase-2001 (pass a name to run one)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).parent))

L3_MIB = 30


@njit(cache=True)
def link_stats(in_ptr, in_src, block_of):
    """Number of links inside a block, and per page the number of in-links from other blocks."""
    inside = 0
    external_in = np.zeros(in_ptr.size - 1, dtype=np.int64)
    for page in range(in_ptr.size - 1):
        for k in range(in_ptr[page], in_ptr[page + 1]):
            if block_of[in_src[k]] == block_of[page]:
                inside += 1
            else:
                external_in[page] += 1
    return inside, external_in


def describe(label, n_pages, n_links, out_degree, in_ptr, in_src, block_of, extra=""):
    n_blocks = int(block_of.max()) + 1
    block_sizes = np.bincount(block_of, minlength=n_blocks)
    inside, external_in = link_stats(in_ptr, in_src, block_of)
    # share of each block's external in-links that land on its single most-linked page
    block_external = np.bincount(block_of, weights=external_in, minlength=n_blocks)
    top_page_external = np.zeros(n_blocks)
    np.maximum.at(top_page_external, block_of, external_in)  # max over each block's pages
    linked = block_external > 0  # blocks with any in-links from outside
    top_share = top_page_external[linked].sum() / block_external[linked].sum()
    vector_mib = 8 * n_pages / 2**20  # one float64 per page
    print(f"\n{label}{extra}")
    print(f"  pages {n_pages:,}   links {n_links:,}   links per page {n_links / n_pages:.1f}   "
          f"no out-links {np.mean(out_degree == 0):.1%}")
    print(f"  rank vector {vector_mib:,.1f} MiB = {vector_mib / L3_MIB:.2f} x L3 ({L3_MIB} MiB)")
    print(f"  blocks {n_blocks:,}   mean size {n_pages / n_blocks:,.1f}   "
          f"median {np.median(block_sizes):,.0f}   largest {block_sizes.max():,} "
          f"({block_sizes.max() / n_pages:.1%} of pages)   "
          f"single-page {np.mean(block_sizes == 1):.1%}")
    print(f"  links inside a block {inside / n_links:.1%}   "
          f"between blocks {1 - inside / n_links:.1%}")
    print(f"  external in-links landing on a block's most-linked page: {top_share:.0%}")


def cnr():
    from blocks import load_blocks
    from datasets import cnr2000_hosts, load_dataset

    A, _ = load_dataset("cnr2000")  # A[i, j] = 1 if page i links to page j
    A_transpose = A.T.tocsr()  # rows = in-link lists
    out_degree = np.diff(A.indptr)
    hosts, _ = cnr2000_hosts()
    graph = (A.shape[0], A.nnz, out_degree, A_transpose.indptr.astype(np.int64),
             A_transpose.indices.astype(np.int32))
    describe("cnr-2000", *graph, hosts.astype(np.int64), " (blocks = hosts)")
    describe("cnr-2000", *graph, load_blocks(name="cnr2000").astype(np.int64),
             " (blocks = merged hosts, as used in the experiments)")


def webbase():
    from bigdata import load_webbase

    web = load_webbase()
    describe("webbase-2001", web["n_pages"], int(web["in_ptr"][-1]),
             np.asarray(web["out_degree"]), np.asarray(web["in_ptr"]), np.asarray(web["in_src"]),
             np.asarray(web["host"]).astype(np.int64), " (blocks = hosts)")


if __name__ == "__main__":
    which = sys.argv[1:] or ["cnr2000", "webbase2001"]  # default: both datasets
    if "cnr2000" in which:
        cnr()
    if "webbase2001" in which:
        webbase()
