"""cnr-2000 loader: downloads the matrix and URLs on first use, caches the adjacency
(A[i, j] = 1 if page i links to j). webbase-2001 is in bigdata.py."""

from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"


def download(url, path):
    """Fetch url to path unless it is already there."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"downloading {url}")
        urllib.request.urlretrieve(url, path)
    return path


# --------------------------------------------------------------------- cnr-2000
# cnr-2000 (LAW): 325,557 pages, 3,216,152 links, 2000 crawl of the Italian
# CNR domain. Matrix from SuiteSparse (LAW/cnr-2000), URLs from LAW; line i of
# the URL file is node i of the matrix. Entry (i, j) means page i links to
# page j (checked: site home pages have many more in-links than out-links).
CNR_MTX_URL = "https://sparse.tamu.edu/MM/LAW/cnr-2000.tar.gz"
CNR_URLS_URL = "http://data.law.di.unimi.it/webdata/cnr-2000/cnr-2000.urls.gz"


def load_cnr2000(cache=True):
    """cnr-2000 adjacency (CSR). Downloads and caches on first call."""
    npz = RAW / "cnr-2000.npz"
    if cache and npz.exists():
        return sp.load_npz(npz).tocsr()
    import tarfile

    import scipy.io

    tgz = download(CNR_MTX_URL, RAW / "cnr-2000.tar.gz")
    mtx = RAW / "cnr-2000" / "cnr-2000.mtx"
    if not mtx.exists():
        with tarfile.open(tgz) as archive:
            archive.extract("cnr-2000/cnr-2000.mtx", RAW, filter="data")
    A = scipy.io.mmread(mtx).tocsr()
    A.setdiag(0)  # drop self-links
    A.eliminate_zeros()
    A.data[:] = 1.0  # unweighted links
    if cache:
        sp.save_npz(npz, A)
    return A


def cnr2000_urls():
    """URL of each page (line i = page i)."""
    path = download(CNR_URLS_URL, RAW / "cnr-2000.urls.gz")
    with gzip.open(path, "rt") as f:
        return f.read().split("\n")[:325_557]  # one URL per matrix node


def host_of(url):
    """Host part of a URL, e.g. www.cnr.it."""
    return url.split("/")[2].lower() if "://" in url else url


def cnr2000_hosts():
    """Host id per page (int array) and the host names."""
    # host id = index of the page's host in the sorted list of names
    names, host = np.unique([host_of(url) for url in cnr2000_urls()], return_inverse=True)
    return host.astype(np.int64), names


DATASETS = {"cnr2000": ("cnr-2000", load_cnr2000)}


def load_dataset(name):
    """(adjacency, display name) for a dataset key in DATASETS."""
    label, loader = DATASETS[name]
    return loader(), label


if __name__ == "__main__":
    for key in DATASETS:
        A, label = load_dataset(key)
        is_dangling = np.diff(A.indptr) == 0  # pages with no out-links
        print(f"{label:<13} n = {A.shape[0]:,}  links = {A.nnz:,}  "
              f"dangling = {is_dangling.sum():,} ({100 * is_dangling.mean():.1f}%)")
