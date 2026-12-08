"""cnr-2000 panels: power vs BlockRank + power and MC vs BlockRank + MC, against work and
wall-clock time, same page order for all. Flags: --replot, --power, --mc."""

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from fast_solvers import blockrank_x0, mc_curve, power_curves, setup, timed_x0  # noqa: E402,I001

import matplotlib.pyplot as plt  # noqa: E402
import numba  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results" / "algorithmic_cnr2000.pkl"
PANELS = ROOT / "figures" / "panels"
ALPHA = 0.85
THREADS = 12
TARGET = 1e-12  # power iteration runs until this true L1 error
MAX_STEPS = 250
POWER_REPEATS = 15  # each step's time is the best of this many interleaved runs
WALK_COUNTS = np.unique(np.logspace(4, 8, 10).astype(int))  # 10 values, 1e4 ... 1e8 walks
X_LABEL = {"work": "work (link traversals)", "seconds": "wall-clock time (s)"}


def run(power_only=False, mc_only=False):
    """Time all curves (power_only / mc_only re-run one part and keep the other's results)."""
    numba.set_num_threads(min(THREADS, numba.config.NUMBA_NUM_THREADS))
    label, true_ranks, graph = setup("cnr2000", ALPHA)
    # a partial re-run starts from the saved results
    results = pickle.loads(RESULTS.read_bytes()) if (power_only or mc_only) else {}
    if mc_only:
        x0, _ = blockrank_x0(graph)  # same estimate; its saved timing is kept
        return run_mc(results, graph, true_ranks, x0)
    results.update(label=label, n_links=graph["n_links"])
    x0, x0_work, x0_seconds = timed_x0(graph)
    results["x0"] = {"seconds": x0_seconds, "work": x0_work,
                     "error": float(np.abs(x0 - true_ranks).sum())}
    curves = power_curves(graph, true_ranks, ALPHA, {"power": None, "blockrank_power": x0},
                          target=TARGET, max_steps=MAX_STEPS, repeats=POWER_REPEATS)
    for name, (seconds, errors) in curves.items():  # x0's cost is added at plot time
        results[name] = {"seconds": seconds, "work": graph["n_links"] * np.arange(errors.size),
                         "error": errors}
    print("power done", flush=True)
    if power_only:
        RESULTS.write_bytes(pickle.dumps(results))
        return results
    return run_mc(results, graph, true_ranks, x0)


def run_mc(results, graph, true_ranks, x0):
    mc_curve(graph, true_ranks, x0, walk_counts=WALK_COUNTS[:2])  # warm-up: compile first
    for name, start in (("mc", None), ("blockrank_mc", x0)):  # x0's cost is added at plot time
        seconds, work, error, std_error = mc_curve(graph, true_ranks, start, WALK_COUNTS)
        results[name] = {"seconds": seconds, "work": work, "error": error,
                         "std_error": std_error}
    results["walk_counts"] = WALK_COUNTS
    print("MC done", flush=True)
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_bytes(pickle.dumps(results))
    return results


def finish_axes(ax, x_axis, title, x_scale="log"):
    ax.set(xscale=x_scale, yscale="log", xlabel=X_LABEL[x_axis], ylabel="L1 error", title=title)
    ax.grid(True, which="major", color="0.9", lw=0.6)
    ax.legend(fontsize=8, loc="lower left")


def draw_power(ax, results, x_axis):
    """Semilog power iteration panel against work or seconds, with the alpha^k error bound."""
    x0_cost = results["x0"][x_axis]
    plain, blockrank = results["power"], results["blockrank_power"]
    ax.plot(plain[x_axis], plain["error"], color="black", lw=1.8, label="power")
    ax.plot(blockrank[x_axis] + x0_cost, blockrank["error"], color="tab:orange", lw=1.8,
            label="BlockRank + power")
    ax.plot(blockrank[x_axis], blockrank["error"], color="tab:orange", lw=1.6, ls="--",
            label="BlockRank + power, x0 precomputed (free)")
    ax.plot(x0_cost, results["x0"]["error"], "*", color="tab:orange", ms=13,
            label="BlockRank estimate x0 alone")
    # bound ||e_k|| <= alpha^k ||e_0|| from the uniform start; k = x / (cost of one step)
    step_cost = results["n_links"] if x_axis == "work" else np.median(np.diff(plain["seconds"]))
    x = np.linspace(0, plain[x_axis][-1], 200)
    ax.plot(x, plain["error"][0] * ALPHA ** (x / step_cost), color="0.55", lw=1.2,
            ls=(0, (5, 3)), label=rf"bound $\alpha^k\,\|e_0\|$ ($\alpha$ = {ALPHA})")
    ax.set_ylim(bottom=1e-13)
    ax.set_xlim(left=0)
    finish_axes(ax, x_axis, f"Power iteration vs {X_LABEL[x_axis].split(' (')[0]}", "linear")


def draw_mc(ax, results, x_axis):
    """Log-log Monte Carlo panel against work or seconds, with the expected -1/2 slope."""
    x0_cost = results["x0"][x_axis]
    plain, blockrank = results["mc"], results["blockrank_mc"]
    ax.errorbar(plain[x_axis], plain["error"], yerr=plain["std_error"], fmt="-o", ms=4,
                capsize=3, color="tab:blue", label="MC")
    ax.errorbar(blockrank[x_axis] + x0_cost, blockrank["error"], yerr=blockrank["std_error"],
                fmt="-o", ms=4, capsize=3, color="tab:green", label="BlockRank + MC")
    ax.errorbar(blockrank[x_axis], blockrank["error"], yerr=blockrank["std_error"], fmt="--s",
                ms=4, capsize=3, color="tab:green", alpha=0.8,
                label="BlockRank + MC, x0 precomputed (free)")
    ax.plot(x0_cost, results["x0"]["error"], "*", color="tab:orange", ms=13,
            label="BlockRank estimate x0 alone")
    # expected slope -1/2 (error ~ N^-1/2), through the middle point of the plain MC curve
    middle = len(plain[x_axis]) // 2
    x = np.geomspace(plain[x_axis][0], plain[x_axis][-1], 50)
    ax.plot(x, plain["error"][middle] * (x / plain[x_axis][middle]) ** -0.5, color="0.55",
            lw=1.2, ls=(0, (5, 3)), label=r"expected slope $-1/2$ ($\propto N^{-1/2}$)")
    finish_axes(ax, x_axis, f"Monte Carlo vs {X_LABEL[x_axis].split(' (')[0]}")


def plot(results):
    """Every panel as its own figure in figures/panels/, then a short summary."""
    PANELS.mkdir(parents=True, exist_ok=True)
    for name, draw in (("power", draw_power), ("mc", draw_mc)):
        for x_axis, suffix in (("work", "work"), ("seconds", "wallclock")):
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            draw(ax, results, x_axis)
            fig.tight_layout()
            out = PANELS / f"{name}_cnr2000_{suffix}.png"
            fig.savefig(out, dpi=200, bbox_inches="tight")
            plt.close(fig)
            print(f"saved {out}")

    x0, n_links = results["x0"], results["n_links"]
    print(f"x0: error {x0['error']:.3f}, {x0['work'] / n_links:.1f} steps of work, "
          f"{1e3 * x0['seconds']:.1f} ms")
    for target in (1e-2, 1e-6, 1e-12):
        cells = []
        for name, curve, x0_included in (("power", results["power"], False),
                                         ("BlockRank", results["blockrank_power"], True),
                                         ("BlockRank, x0 free", results["blockrank_power"], False)):
            reached = curve["error"] < target
            k = np.argmax(reached) if reached.any() else -1  # first step below the target
            work = curve["work"][k] + (x0["work"] if x0_included else 0)  # add x0's cost if counted
            seconds = curve["seconds"][k] + (x0["seconds"] if x0_included else 0)
            cells.append(f"{name} {work / n_links:5.1f} steps {1e3 * seconds:6.1f} ms")
        print(f"  to {target:g}: " + " | ".join(cells))


if __name__ == "__main__":
    if "--replot" in sys.argv:
        plot(pickle.loads(RESULTS.read_bytes()))
    else:
        plot(run(power_only="--power" in sys.argv, mc_only="--mc" in sys.argv))
