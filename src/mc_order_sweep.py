"""Monte Carlo walker order on the cache_sweep subgraphs: random order vs grouped by
block vs start-page order, same 10^7 starts. Use --plot to replot saved results."""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numba
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import fast_kernels as fk  # noqa: E402
from bigdata import load_webbase  # noqa: E402
from cache_sweep import (  # noqa: E402
    FRACTIONS, L3_MIB, MC_WALKS, multiples_of_l3, permute, save_panel, subgraph, transpose,
)

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results" / "mc_order_sweep.pkl"
ALPHA = 0.85
VARIANTS = ("random order", "grouped", "start order")


def time_variants(out_ptr, out_dst, block_of, n_pages, rng):
    """Seconds for the same MC_WALKS start pages in the three walker orders
    (best of 2, alternating which variant runs first)."""
    start_pages = np.sort(rng.integers(0, n_pages, MC_WALKS)).astype(np.int64)  # uniform starts
    weights = np.full(MC_WALKS, (1 - ALPHA) / MC_WALKS)
    shuffled = start_pages[rng.permutation(MC_WALKS)]  # same starts, random order
    out_degree = np.diff(out_ptr)
    runs = {
        "random order": lambda seed: fk.walk_one_at_a_time(
            out_ptr, out_dst, out_degree, shuffled, weights, ALPHA, seed),
        "grouped": lambda seed: fk.walk_grouped_by_block(
            out_ptr, out_dst, out_degree, block_of, start_pages, weights, ALPHA, seed),
        "start order": lambda seed: fk.walk_one_at_a_time(
            out_ptr, out_dst, out_degree, start_pages, weights, ALPHA, seed),
    }
    best = {name: np.inf for name in runs}
    for repeat in range(2):
        for name in (VARIANTS if repeat % 2 == 0 else VARIANTS[::-1]):
            start = time.perf_counter()
            runs[name](repeat)
            best[name] = min(best[name], time.perf_counter() - start)
    return best


def main():
    numba.set_num_threads(12)
    web = load_webbase()
    out_ptr, out_dst = transpose(np.asarray(web["in_ptr"]), np.asarray(web["in_src"]),
                                 web["n_pages"])
    rng = np.random.default_rng(0)
    host_order = rng.permutation(int(np.asarray(web["host"]).max()) + 1)  # as in cache_sweep.py
    results = []
    for fraction in FRACTIONS:
        clock = time.perf_counter()
        in_ptr, in_src, sub_host = subgraph(web, out_ptr, out_dst, host_order, fraction)
        n_pages = sub_host.size
        new_to_old = np.argsort(sub_host, kind="stable")  # host-sorted page order
        sorted_in_ptr, sorted_in_src = permute(in_ptr, in_src, new_to_old)
        sorted_out_ptr, sorted_out_dst = transpose(sorted_in_ptr, sorted_in_src, n_pages)
        del sorted_in_ptr, sorted_in_src  # free memory before the walks
        result = {"fraction": fraction, "n_pages": n_pages, "vector_mib": 8 * n_pages / 2**20,
                  "mc_seconds": time_variants(sorted_out_ptr, sorted_out_dst,
                                              sub_host[new_to_old], n_pages, rng)}
        results.append(result)
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_bytes(pickle.dumps(results))  # save after every size
        print(f"[{fraction:.4g}] {n_pages:,} pages ({result['vector_mib'] / L3_MIB:.3f} x L3): "
              + ", ".join(f"{k} {v:.2f} s" for k, v in result["mc_seconds"].items())
              + f" ({time.perf_counter() - clock:.0f}s)", flush=True)
    plot(results)


def draw(ax, results):
    x = multiples_of_l3(results)
    seconds = {name: [r["mc_seconds"][name] for r in results] for name in VARIANTS}
    ax.plot(x, seconds["random order"], color="#86b6ef", ls=":", marker="o", ms=4,
            label="MC, walkers in random order (one at a time)")
    ax.plot(x, seconds["grouped"], color="tab:blue", ls="--", marker="s", ms=4,
            label="MC, walkers grouped by block")
    ax.plot(x, seconds["start order"], color="0.6", ls="-", marker="o", ms=3, lw=1,
            label="reference: walkers in start-page order")
    ax.set(ylabel=f"seconds for {MC_WALKS:.0e} walks", title="Monte Carlo: walking within blocks")


def plot(results):
    save_panel("mc_order_webbase", draw, results)
    print()
    print(f"{'x L3':>8}" + "".join(f"{name:>16}" for name in VARIANTS))
    for r, x in zip(results, multiples_of_l3(results)):
        print(f"{x:>8.3f}" + "".join(f"{r['mc_seconds'][name]:>15.2f}s" for name in VARIANTS))


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot(pickle.loads(RESULTS.read_bytes()))
    else:
        main()
