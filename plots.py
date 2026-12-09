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


def _rolling(values, window):
    """Simple rolling average."""
    out = []
    for i in range(len(values)):
        lo = max(0, i - window + 1)
        out.append(sum(values[lo:i + 1]) / (i - lo + 1))
    return out


def plot_all_traces(traces, n_bays, title, path, window=20):
    """Queue length over time for multiple strategies on one chart.

    traces: dict of strategy_name -> trace list (each entry has 't', 'queue').
    window: rolling-average window in steps.
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    for name, trace in sorted(traces.items()):
        ts = [p["t"] for p in trace]
        smoothed = _rolling([p["queue"] for p in trace], window)
        ax.plot(ts, smoothed, label=name, linewidth=1.4)
    ax.set_xlabel("time step")
    ax.set_ylabel(f"entry queue length ({window}-step avg)")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3)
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