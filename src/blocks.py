"""cnr-2000 blocks: hosts from the URLs, with hosts whose in-links mostly come from
outside merged into their main linking block. Run this file to rebuild and summarise."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "blocks"


def block_link_counts(A, block_of):
    """Dense matrix counts[I, J] = number of links from block I to block J."""
    n_pages = A.shape[0]
    n_blocks = int(block_of.max()) + 1
    # membership[i, I] = 1 if page i is in block I
    membership = sp.csr_matrix((np.ones(n_pages), (np.arange(n_pages), block_of)),
                               shape=(n_pages, n_blocks))
    return (membership.T @ A @ membership).toarray()


def block_stats(A, block_of):
    """Per-block size, retention (share of in-links from inside) and stay probability."""
    links = A.tocoo()  # links.row[k] -> links.col[k]
    internal = block_of[links.row] == block_of[links.col]  # link stays inside its block
    n_blocks = int(block_of.max()) + 1
    in_links = np.bincount(block_of[links.col], minlength=n_blocks)  # in-links per block
    internal_in_links = np.bincount(block_of[links.col], weights=internal, minlength=n_blocks)
    out_degree = np.diff(A.tocsr().indptr)  # out-links per page
    internal_out_links = np.bincount(links.row, weights=internal, minlength=A.shape[0])
    # per page: chance that a random out-link stays in the block
    stay_share = np.divide(internal_out_links, out_degree, out=np.zeros(A.shape[0]),
                           where=out_degree > 0)
    size = np.bincount(block_of, minlength=n_blocks)
    return {
        "size": size,
        "retention": np.divide(internal_in_links, in_links, out=np.zeros(n_blocks),
                               where=in_links > 0),
        "stay": np.bincount(block_of, weights=stay_share, minlength=n_blocks) / size,
        "internal_link_frac": internal.mean(),
    }


def enforce_retention(A, block_of, min_retention=0.5, max_rounds=50, verbose=True):
    """Merge each block whose retention < min_retention into the block sending it the
    most in-links, repeating until every block passes."""
    block_of = np.unique(block_of, return_inverse=True)[1]  # labels 0, 1, 2, ...
    for round_no in range(max_rounds):
        stats = block_stats(A, block_of)
        failing = np.flatnonzero(stats["retention"] < min_retention)  # blocks to merge this round
        n_blocks = block_of.max() + 1
        if verbose:
            print(f"  round {round_no}: {n_blocks:,} blocks, {failing.size:,} below retention "
                  f"{min_retention}")
        if failing.size == 0 or n_blocks == 1:
            break
        links_out = sp.csr_matrix(block_link_counts(A, block_of))  # [I, J] = links I -> J
        links_out.setdiag(0)  # only links between different blocks count
        links_out.eliminate_zeros()
        links_in = links_out.T.tocsr()  # [I, J] = links J -> I (in-links of I by source)
        merge_into = np.full(failing.size, -1)  # -1 = no neighbour to merge into
        for t, block in enumerate(failing):
            row = links_in.getrow(block)
            if row.nnz == 0:
                row = links_out.getrow(block)  # no outside in-links: follow its out-links
            if row.nnz:
                merge_into[t] = row.indices[np.argmax(row.data)]  # strongest neighbour
        has_target = merge_into >= 0
        merges = sp.csr_matrix((np.ones(int(has_target.sum())),
                                (failing[has_target], merge_into[has_target])),
                               shape=(n_blocks, n_blocks))
        _, new_label = connected_components(merges, directed=False)  # chains A->B->C merge too
        block_of = new_label[block_of]  # relabel pages by their merged block
    return np.unique(block_of, return_inverse=True)[1]  # relabel 0, 1, 2, ... again


def host_blocks(A, min_retention=0.5, verbose=True):
    """One block per cnr-2000 host, then the retention merge."""
    from datasets import cnr2000_hosts

    hosts, names = cnr2000_hosts()
    if verbose:
        print(f"hosts: {names.size:,}")
    return enforce_retention(A, hosts, min_retention, verbose=verbose)


def block_path(min_retention=0.5, name="cnr2000"):
    return OUT / f"{name}_hosts_ret{min_retention:g}.npy"


def load_blocks(min_retention=0.5, name="cnr2000"):
    """Saved block per page, built first if missing (preprocessing, never timed)."""
    if name != "cnr2000":
        raise ValueError(f"blocks are built here for cnr2000 only, not {name!r}")
    path = block_path(min_retention, name)
    if not path.exists():
        from datasets import load_dataset

        OUT.mkdir(parents=True, exist_ok=True)
        np.save(path, host_blocks(load_dataset(name)[0], min_retention))
    return np.load(path)


def summarize(A, block_of):
    stats = block_stats(A, block_of)
    size, retention, stay = stats["size"], stats["retention"], stats["stay"]

    def quartiles(a):
        return " / ".join(f"{v:.3g}" for v in np.percentile(a, [0, 25, 50, 75, 100]))

    print(f"\n{size.size:,} blocks; links inside a block: "
          f"{100 * stats['internal_link_frac']:.1f}%")
    print(f"  block size     min/25/50/75/max: {quartiles(size)}   "
          f"(largest = {100 * size.max() / size.sum():.1f}% of pages)")
    print(f"  retention r_I  min/25/50/75/max: {quartiles(retention)}")
    print(f"  stay prob s_I  min/25/50/75/max: {quartiles(stay)}")
    page_share = size / size.sum()  # weight each block by its share of pages
    print(f"  page-weighted mean retention {np.dot(page_share, retention):.3f}, "
          f"stay {np.dot(page_share, stay):.3f}")


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from datasets import load_dataset

    parser = argparse.ArgumentParser(description=__doc__.split(chr(10))[0])
    parser.add_argument("--min-retention", type=float, default=0.5,
                        help="min share of a block's in-links that come from inside it")
    args = parser.parse_args()

    A, label = load_dataset("cnr2000")
    print(label)
    block_of = host_blocks(A, args.min_retention)
    summarize(A, block_of)
    OUT.mkdir(parents=True, exist_ok=True)
    path = block_path(args.min_retention, "cnr2000")
    np.save(path, block_of)
    print()
    print(f"saved {path}")
