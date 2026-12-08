"""Memory-lean loader for webbase-2001 (118M pages, 1B links): plain index arrays,
cached as memory-mapped .npy files. Run this file to build the cache and print stats."""

from __future__ import annotations

import gzip
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "webbase-2001"
CHUNK = 50_000_000  # links read from disk at a time
ARRAYS = ("in_ptr", "in_src", "out_degree", "host", "is_root")  # cached .npy files


# --------------------------------------------------------------------- kernels
@njit(cache=True)
def count_self_links(in_ptr, in_src):
    count = 0
    for page in range(in_ptr.size - 1):
        for k in range(in_ptr[page], in_ptr[page + 1]):
            if in_src[k] == page:  # link from page to itself
                count += 1
    return count


@njit(cache=True)
def drop_self_links(in_ptr, in_src):
    """In-link arrays without links from a page to itself."""
    n_pages = in_ptr.size - 1
    new_ptr = np.empty(n_pages + 1, dtype=np.int64)
    new_src = np.empty(in_src.size, dtype=np.int32)  # upper bound; trimmed on return
    slot = 0  # next free position in new_src
    new_ptr[0] = 0
    for page in range(n_pages):
        for k in range(in_ptr[page], in_ptr[page + 1]):
            if in_src[k] != page:
                new_src[slot] = in_src[k]
                slot += 1
        new_ptr[page + 1] = slot  # this page's kept links end here
    return new_ptr, new_src[:slot]


# ------------------------------------------------------------------- building
def read_mat():
    """In-link arrays from the SuiteSparse .mat file (HDF5; CSC column j = pages linking to j)."""
    import h5py

    with h5py.File(RAW / "webbase-2001.mat", "r") as f:
        A = f["Problem/A"]
        in_ptr = A["jc"][:].astype(np.int64)  # column pointers
        n_links = A["ir"].shape[0]  # row indices: one source page per link
        in_src = np.empty(n_links, dtype=np.int32)  # stored as uint64; 32 bits suffice here
        clock = time.perf_counter()
        for first in range(0, n_links, CHUNK):  # read in chunks to bound memory
            last = min(first + CHUNK, n_links)
            in_src[first:last] = A["ir"][first:last]
            print(f"  read links {last / n_links:6.1%} ({time.perf_counter() - clock:.0f}s)",
                  flush=True)
    return in_ptr, in_src


def hosts_from_urls(n_pages):
    """Host id per page and a root-page flag (URL is http://host/), streamed from the URL list."""
    host_ids = {}
    host = np.empty(n_pages, dtype=np.int32)
    is_root = np.zeros(n_pages, dtype=bool)
    clock = time.perf_counter()
    with gzip.open(RAW / "webbase-2001.urls.gz", "rb") as f:
        for page, line in enumerate(f):
            if page >= n_pages:  # ignore any URLs past the matrix size
                break
            parts = line.rstrip(b"\r\n").split(b"/", 3)  # [b"http:", b"", host, path]
            name = parts[2].lower() if len(parts) > 2 else line.strip()
            host[page] = host_ids.setdefault(name, len(host_ids))  # new hosts get the next id
            is_root[page] = len(parts) == 3 or parts[3] == b""  # empty path means a home page
            if page % 20_000_000 == 0 and page:
                print(f"  urls {page / n_pages:6.1%} ({time.perf_counter() - clock:.0f}s, "
                      f"{len(host_ids):,} hosts)", flush=True)
    return host, is_root, len(host_ids)


def build_webbase():
    clock = time.perf_counter()
    print("reading webbase-2001.mat ...")
    in_ptr, in_src = read_mat()
    n_pages = in_ptr.size - 1
    n_self = count_self_links(in_ptr, in_src)
    if n_self:  # skip the copy when there is nothing to drop
        in_ptr, in_src = drop_self_links(in_ptr, in_src)
    # each in-link j <- i is an out-link of i
    out_degree = np.bincount(in_src, minlength=n_pages).astype(np.int32)
    print(f"  {n_pages:,} pages, {in_src.size:,} links after removing {n_self:,} self-links "
          f"({time.perf_counter() - clock:.0f}s)")
    print("reading host names ...")
    host, is_root, n_hosts = hosts_from_urls(n_pages)
    for name, array in zip(ARRAYS, (in_ptr, in_src, out_degree, host, is_root)):  # write cache
        np.save(RAW / f"{name}.npy", array)
    print(f"cached in {RAW} ({time.perf_counter() - clock:.0f}s total, {n_hosts:,} hosts)")


def load_webbase(mmap=True):
    """Dict of in_ptr/in_src (in-links), out_degree, host, is_root and n_pages; builds the
    cache on first use."""
    if not (RAW / "host.npy").exists():  # no cache yet: build it from the raw files
        build_webbase()
    web = {name: np.load(RAW / f"{name}.npy", mmap_mode="r" if mmap else None)
           for name in ARRAYS}
    web["n_pages"] = web["in_ptr"].size - 1
    return web


if __name__ == "__main__":
    web = load_webbase()
    n_pages, in_ptr = web["n_pages"], web["in_ptr"]
    out_degree, host = np.asarray(web["out_degree"]), np.asarray(web["host"])
    in_degree = np.diff(in_ptr)  # length of each page's in-link list
    n_hosts = int(host.max()) + 1  # host ids are 0..n_hosts-1
    host_sizes = np.bincount(host, minlength=n_hosts)
    host_runs = int(np.count_nonzero(np.diff(host) != 0)) + 1  # runs of same-host pages
    print(f"n = {n_pages:,}, links = {int(in_ptr[-1]):,}, hosts = {n_hosts:,}")
    print(f"pages with no out-links: {np.mean(out_degree == 0):.1%}; "
          f"rank vector = {8 * n_pages / 2**20:.0f} MiB")
    print(f"host runs in page order: {host_runs:,} (= hosts means each host is contiguous)")
    print(f"host size: median {np.median(host_sizes):.0f}, max {host_sizes.max():,} "
          f"({host_sizes.max() / n_pages:.1%}), single-page hosts {np.mean(host_sizes == 1):.1%}")
    # link direction check: home pages should have far more in-links than out-links
    # if the stored columns are in-link lists
    is_root = np.asarray(web["is_root"])
    print(f"root pages: {is_root.sum():,}; mean in-degree {in_degree[is_root].mean():.1f}, "
          f"mean out-degree {out_degree[is_root].mean():.1f} (in >> out means columns are in-links)")
    sys.exit(0)
