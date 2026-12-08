"""Cache effects on webbase-2001: power-step and Monte Carlo cost, scrambled vs host-sorted,
on subgraphs shrinking from 30x L3 to below L2. Use --plot to replot saved results."""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numba
import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).parent))
import fast_kernels as fk  # noqa: E402
from bigdata import load_webbase  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results" / "cache_sweep.pkl"
PANELS = ROOT / "figures" / "panels"
ALPHA = 0.85
THREADS = 12
FRACTIONS = tuple(2.0 ** -k for k in range(11))  # keep 1, 1/2, ..., 1/1024 of the pages
TARGET = 1e-4  # power iteration is timed until this true L1 error
TRUTH_BOUND = 1e-9  # guaranteed L1 accuracy of the reference PageRank
MC_WALKS = 10**7
L3_MIB, L2_MIB = 30, 2  # cache sizes of the test machine
ORDERS = ("scrambled", "host-sorted")


# ----------------------------------------------------------- graph building
@njit(cache=True)
def transpose(ptr, idx, n_cols):
    """Transpose of a sparse pattern (in-links <-> out-links), 32-bit indices."""
    count = np.zeros(n_cols + 1, dtype=np.int64)
    for k in range(idx.size):  # count entries per column
        count[idx[k] + 1] += 1
    for col in range(n_cols):  # running sum -> start of each new row
        count[col + 1] += count[col]
    next_slot = count[:-1].copy()  # next free position in each new row
    new_idx = np.empty(idx.size, dtype=np.int32)
    for row in range(ptr.size - 1):
        for k in range(ptr[row], ptr[row + 1]):
            col = idx[k]
            new_idx[next_slot[col]] = row  # entry (row, col) becomes (col, row)
            next_slot[col] += 1
    return count, new_idx


@njit(parallel=True, cache=True)
def fill_rewired(out_ptr, out_dst, kept_pages, new_id, sub_ptr, sub_dst):
    """Copy the out-links of the kept pages, each target relabeled through new_id."""
    for row in prange(kept_pages.size):
        page = kept_pages[row]
        slot = sub_ptr[row]  # where this page's links start in sub_dst
        for k in range(out_ptr[page], out_ptr[page + 1]):
            sub_dst[slot] = new_id[out_dst[k]]
            slot += 1


def shrink(out_ptr, out_dst, keep, seed=1):
    """In-link arrays of the subgraph on the kept pages, plus the kept pages' old ids;
    links into dropped pages are redirected to a stand-in kept page."""
    kept_pages = np.flatnonzero(keep)
    # each dropped page gets one fixed random stand-in, so popular targets stay popular
    # (keeps out-degrees and the ~6% share of links between hosts at every size)
    new_id = np.random.default_rng(seed).integers(0, kept_pages.size, keep.size).astype(np.int32)
    new_id[kept_pages] = np.arange(kept_pages.size, dtype=np.int32)  # kept pages: 0, 1, 2, ...
    sub_ptr = np.zeros(kept_pages.size + 1, dtype=np.int64)
    np.cumsum(np.diff(out_ptr)[kept_pages], out=sub_ptr[1:])  # out-degrees are unchanged
    sub_dst = np.empty(int(sub_ptr[-1]), dtype=np.int32)
    fill_rewired(out_ptr, out_dst, kept_pages, new_id, sub_ptr, sub_dst)
    return transpose(sub_ptr, sub_dst, kept_pages.size), kept_pages


@njit(parallel=True, cache=True)
def fill_permuted(in_ptr, in_src, new_to_old, old_to_new, new_ptr, new_src):
    """In-link lists in the new page order, with relabeled (and sorted) sources."""
    for new_page in prange(new_to_old.size):
        old_page = new_to_old[new_page]
        first = new_ptr[new_page]
        n_in = in_ptr[old_page + 1] - in_ptr[old_page]
        for t in range(n_in):
            new_src[first + t] = old_to_new[in_src[in_ptr[old_page] + t]]
        if n_in > 1:  # keep each page's in-links sorted, as for every order
            new_src[first:first + n_in] = np.sort(new_src[first:first + n_in])


def permute(in_ptr, in_src, new_to_old):
    """Relabel pages so new page r is old page new_to_old[r]."""
    old_to_new = np.empty(new_to_old.size, dtype=np.int32)
    old_to_new[new_to_old] = np.arange(new_to_old.size, dtype=np.int32)  # inverse permutation
    new_ptr = np.zeros(new_to_old.size + 1, dtype=np.int64)
    np.cumsum(np.diff(in_ptr)[new_to_old], out=new_ptr[1:])  # in-degrees in the new order
    new_src = np.empty(in_src.size, dtype=np.int32)
    fill_permuted(in_ptr, in_src, new_to_old.astype(np.int64), old_to_new, new_ptr, new_src)
    return new_ptr, new_src


def subgraph(web, out_ptr, out_dst, host_order, fraction):
    """In-link arrays and host label per page of the subgraph with `fraction` of the pages
    (whole hosts taken in host_order, links rewired as in shrink)."""
    host = np.asarray(web["host"])
    host_sizes = np.bincount(host)
    # smallest number of hosts (in host_order) that reaches the wanted page count
    n_hosts = int(np.searchsorted(np.cumsum(host_sizes[host_order]), fraction * web["n_pages"])) + 1
    keep_host = np.zeros(host_sizes.size, dtype=bool)
    keep_host[host_order[:n_hosts]] = True
    if fraction >= 1:  # full graph: use the stored arrays as they are
        in_ptr, in_src = np.asarray(web["in_ptr"]), np.asarray(web["in_src"])
        kept_pages = np.arange(web["n_pages"])
    else:
        (in_ptr, in_src), kept_pages = shrink(out_ptr, out_dst, keep_host[host])
    # host labels renumbered 0, 1, 2, ... within the subgraph
    sub_host = np.unique(host[kept_pages], return_inverse=True)[1].astype(np.int64)
    return in_ptr, in_src, sub_host


# ------------------------------------------------------------ measurements
@njit(parallel=True, cache=True)
def l1_dist(a, b):
    total = 0.0
    for i in prange(a.size):
        total += abs(a[i] - b[i])
    return total


def time_step(step_args, n_pages, repeats=3, steps=5):
    """Seconds per power step: best of `repeats` runs of `steps` steps."""
    ranks = np.full(n_pages, 1.0 / n_pages)
    new_ranks, sent = np.empty(n_pages), np.empty(n_pages)
    fk.power_step(*step_args, ranks, new_ranks, sent)  # warm-up (compiles)
    best = np.inf
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(steps):
            fk.power_step(*step_args, ranks, new_ranks, sent)
            ranks, new_ranks = new_ranks, ranks
        best = min(best, (time.perf_counter() - start) / steps)
    return best


def true_pagerank(step_args, n_pages):
    """PageRank to a guaranteed L1 error below TRUTH_BOUND."""
    ranks = np.full(n_pages, 1.0 / n_pages)
    new_ranks, sent = np.empty(n_pages), np.empty(n_pages)
    for _ in range(20_000):
        fk.power_step(*step_args, ranks, new_ranks, sent)
        step_size = l1_dist(ranks, new_ranks)
        ranks, new_ranks = new_ranks, ranks
        if step_size / (1 - ALPHA) < TRUTH_BOUND:  # error <= step size / (1 - alpha)
            break
    return ranks / ranks.sum()


def steps_to_target(step_args, n_pages, true_ranks, max_steps=400):
    """Power steps from the uniform vector until the true L1 error is below TARGET."""
    ranks = np.full(n_pages, 1.0 / n_pages)
    new_ranks, sent = np.empty(n_pages), np.empty(n_pages)
    for k in range(1, max_steps + 1):
        fk.power_step(*step_args, ranks, new_ranks, sent)
        ranks, new_ranks = new_ranks, ranks
        if l1_dist(ranks, true_ranks) < TARGET:
            return k
    return np.nan


def time_walks(out_ptr, out_dst, n_pages, rng):
    """Seconds for MC_WALKS plain Monte Carlo walks (starts sorted by page id), best of 2."""
    start_pages = np.sort(rng.integers(0, n_pages, MC_WALKS)).astype(np.int64)
    weights = np.full(MC_WALKS, (1 - ALPHA) / MC_WALKS)
    out_degree = np.diff(out_ptr)
    best = np.inf
    for repeat in range(2):
        start = time.perf_counter()
        fk.walk_one_at_a_time(out_ptr, out_dst, out_degree, start_pages, weights, ALPHA, repeat)
        best = min(best, time.perf_counter() - start)
    return best


# ------------------------------------------------------------------- sizes
def run_size(web, out_ptr, out_dst, host_order, fraction, rng):
    """All measurements on one subgraph size, in both page orders."""
    clock = time.perf_counter()
    in_ptr, in_src, sub_host = subgraph(web, out_ptr, out_dst, host_order, fraction)
    n_pages = sub_host.size
    result = {"fraction": fraction, "n_pages": n_pages, "n_links": int(in_src.size),
              "n_hosts": int(sub_host.max() + 1), "vector_mib": 8 * n_pages / 2**20,
              "step_seconds": {}, "mc_seconds": {}}
    print(f"\n[{fraction:.4g}] {n_pages:,} pages, {in_src.size:,} links, "
          f"{result['n_hosts']:,} hosts, vector {result['vector_mib']:.1f} MiB = "
          f"{result['vector_mib'] / L3_MIB:.3f} x L3", flush=True)
    for order in ("host-sorted", "scrambled"):
        if order == "host-sorted":  # pages of each host next to each other
            new_to_old = np.argsort(sub_host, kind="stable")
        else:
            new_to_old = rng.permutation(n_pages)  # random page order
        order_in_ptr, order_in_src = permute(in_ptr, in_src, new_to_old)
        out_degree = np.bincount(order_in_src, minlength=n_pages)  # times each page is a source
        inv_out_degree = np.divide(1.0, out_degree, out=np.zeros(n_pages), where=out_degree > 0)
        step_args = (order_in_ptr, order_in_src, inv_out_degree, out_degree == 0, ALPHA)
        result["step_seconds"][order] = time_step(step_args, n_pages)
        if order == "host-sorted":  # the step count does not depend on the page order
            result["power_steps"] = steps_to_target(step_args, n_pages,
                                                    true_pagerank(step_args, n_pages))
        order_out_ptr, order_out_dst = transpose(order_in_ptr, order_in_src, n_pages)
        del order_in_ptr, order_in_src, step_args  # free memory before the walks
        result["mc_seconds"][order] = time_walks(order_out_ptr, order_out_dst, n_pages, rng)
        del order_out_ptr, order_out_dst
        print(f"  {order}: {1e3 * result['step_seconds'][order]:.1f} ms/step, MC "
              f"{result['mc_seconds'][order]:.2f} s ({time.perf_counter() - clock:.0f}s)",
              flush=True)
    return result


def main():
    numba.set_num_threads(min(THREADS, numba.config.NUMBA_NUM_THREADS))
    web = load_webbase()
    print("building the out-link arrays of the full graph ...", flush=True)
    out_ptr, out_dst = transpose(np.asarray(web["in_ptr"]), np.asarray(web["in_src"]),
                                 web["n_pages"])
    rng = np.random.default_rng(0)
    host_order = rng.permutation(int(np.asarray(web["host"]).max()) + 1)  # hosts kept first
    results = []
    for fraction in FRACTIONS:
        results.append(run_size(web, out_ptr, out_dst, host_order, fraction, rng))
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        RESULTS.write_bytes(pickle.dumps(results))  # save after every size
    plot(results)


# ------------------------------------------------------------------ panels
SCRAMBLED_STYLE = dict(color="0.45", ls=":", marker="o", ms=4)
SORTED_STYLE = dict(color="black", ls="-", marker="o", ms=4)
STYLES = (("scrambled", SCRAMBLED_STYLE), ("host-sorted", SORTED_STYLE))


def multiples_of_l3(results):
    """x-axis: rank-vector size in multiples of the L3 cache."""
    return np.array([r["vector_mib"] for r in results]) / L3_MIB


def draw_step_cost(ax, results):
    for order, style in STYLES:
        ax.plot(multiples_of_l3(results),
                [1e9 * r["step_seconds"][order] / r["n_links"] for r in results],
                label=f"power, {order}", **style)
    ax.set(ylabel="ns per link per power step", title="Cost of one power step")


def draw_time_to_target(ax, results):
    for order, style in STYLES:
        ax.plot(multiples_of_l3(results),
                [r["power_steps"] * r["step_seconds"][order] for r in results],
                label=f"power, {order}", **style)
    ax.set(ylabel=f"seconds to L1 error {TARGET:g}", title="Power iteration: time to target")


def draw_time_to_target_loglog(ax, results):
    draw_time_to_target(ax, results)
    n_links = np.array([r["n_links"] for r in results], float)
    sorted_seconds = np.array([r["power_steps"] * r["step_seconds"]["host-sorted"]
                               for r in results])
    middle = len(n_links) // 2  # reference line: time proportional to the number of links
    ax.plot(multiples_of_l3(results), sorted_seconds[middle] * n_links / n_links[middle],
            color="0.6", lw=1, ls=(0, (5, 3)), label="proportional to links (slope 1)")


def draw_sorting_speedup(ax, results):
    ax.plot(multiples_of_l3(results),
            [r["step_seconds"]["scrambled"] / r["step_seconds"]["host-sorted"] for r in results],
            color="black", marker="o", ms=4, label="power step: scrambled / host-sorted time")
    ax.axhline(1.0, color="0.6", lw=1, ls=":")
    ax.set(ylabel="speedup from host-sorting", title="Power iteration: speedup from sorting")


def draw_mc_order(ax, results):
    for order, style in STYLES:
        style = dict(style, color="tab:blue" if order == "host-sorted" else "#86b6ef")
        ax.plot(multiples_of_l3(results), [r["mc_seconds"][order] for r in results],
                label=f"MC, {order}", **style)
    ax.set(ylabel=f"seconds for {MC_WALKS:.0e} walks", title="Monte Carlo: page order")


def save_panel(name, draw, results, ylog=False):
    """One panel as figures/panels/{name}.png, with the cache-size x-axis and L2/L3 markers."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    draw(ax, results)
    ax.set_xscale("log")
    if ylog:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)
    ax.set_xlabel(f"rank-vector size (multiples of the {L3_MIB} MiB L3 cache)")
    for x, label in ((1.0, "L3"), (L2_MIB / L3_MIB, "L2 (per core)")):
        ax.axvline(x, color="0.75", lw=1)
        bottom, top = ax.get_ylim()
        text_y = bottom * (top / bottom) ** 0.02 if ylog else top * 0.02  # just above the axis
        ax.text(x * 1.06, text_y, label, color="0.5", va="bottom", fontsize=8)
    ax.grid(True, which="major", color="0.9", lw=0.6)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    PANELS.mkdir(parents=True, exist_ok=True)
    out = PANELS / f"{name}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


def plot(results):
    for name, draw, ylog in (("step_cost", draw_step_cost, False),
                             ("time_to_target", draw_time_to_target, False),
                             ("time_to_target_loglog", draw_time_to_target_loglog, True),
                             ("sorting_speedup", draw_sorting_speedup, False),
                             ("mc_order", draw_mc_order, False)):
        save_panel(f"cache_webbase_{name}", draw, results, ylog)
    # summary table: one row per subgraph size
    print(f"\n{'x L3':>8}" + "".join(f"{o + ' ms/step':>22}" for o in ORDERS)
          + f"{'steps':>7}" + "".join(f"{'MC ' + o + ' s':>18}" for o in ORDERS))
    for r, x in zip(results, multiples_of_l3(results)):
        print(f"{x:>8.3f}" + "".join(f"{1e3 * r['step_seconds'][o]:>22.2f}" for o in ORDERS)
              + f"{r['power_steps']:>7}"
              + "".join(f"{r['mc_seconds'][o]:>18.2f}" for o in ORDERS))


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot(pickle.loads(RESULTS.read_bytes()))
    else:
        main()
