"""Charts. Needs matplotlib:  pip install matplotlib"""
import os

import matplotlib
matplotlib.use("Agg")           # draw to files, no window needed
import matplotlib.pyplot as plt

from metrics import summarise


def plot_metric(rows, metric, title, ylabel, path):
    """Grouped bars: one group per layout, one bar per strategy,
    with 95% intervals as error bars."""
    summary = summarise(rows, metric)
    layouts = sorted({k[0] for k in summary})
    strategies = sorted({k[1] for k in summary})
    width = 0.8 / len(strategies)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, strat in enumerate(strategies):
        means = [summary[(lay, strat)]["mean"] for lay in layouts]
        lower = [summary[(lay, strat)]["mean"] - summary[(lay, strat)]["ci_lo"]
                 for lay in layouts]
        upper = [summary[(lay, strat)]["ci_hi"] - summary[(lay, strat)]["mean"]
                 for lay in layouts]
        xs = [j + (i - (len(strategies) - 1) / 2) * width
              for j in range(len(layouts))]
        ax.bar(xs, means, width, yerr=[lower, upper], capsize=2, label=strat)

    ax.set_xticks(range(len(layouts)))
    ax.set_xticklabels(layouts)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_trace(trace, n_bays, title, path):
    """Occupancy and queue length over time for a single run."""
    ts = [p["t"] for p in trace]
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(ts, [p["occupancy"] for p in trace], label="bays occupied")
    ax.plot(ts, [p["queue"] for p in trace], label="entry queue")
    ax.axhline(n_bays, linestyle="--", linewidth=1, color="grey")
    ax.set_xlabel("time step")
    ax.set_ylabel("cars / bays")
    ax.set_title(title)
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path