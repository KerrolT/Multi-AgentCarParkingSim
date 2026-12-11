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

def plot_sweep(rows, metric, title, ylabel, path):
    """One line per strategy across arrival rates, with 95% intervals."""
    summary = summarise(rows, metric, by=("strategy", "arrival_rate"))
    rates = sorted({k[1] for k in summary})
    fig, ax = plt.subplots(figsize=(9, 5))
    for strat in sorted({k[0] for k in summary}):
        s = [summary[(strat, r)] for r in rates]
        ax.errorbar(rates, [x["mean"] for x in s],
                    yerr=[[x["mean"] - x["ci_lo"] for x in s],
                          [x["ci_hi"] - x["mean"] for x in s]],
                    marker="o", markersize=4, capsize=3, linewidth=1.4,
                    label=strat)
    ax.set_xlabel("arrival rate (cars per step)")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_mean_traces(traces, title, path, baseline=None, warmup=150,
                     window=20):
    """Queue length over time, averaged over seeds, with a 95% band.

    traces: {strategy: [trace per seed]}; all strategies must share seeds.
    baseline: if given, plot each strategy minus that strategy, seed by seed
              (paired), which makes small differences visible.
    warmup: steps shaded grey while the car park is still filling up.
    """
    def queues(trace):
        return [p["queue"] for p in trace]

    fig, ax = plt.subplots(figsize=(11, 5))
    for name, runs in sorted(traces.items()):
        if name == baseline:
            continue
        series = [queues(t) for t in runs]
        if baseline is not None:
            series = [[a - b for a, b in zip(s, queues(base))]
                      for s, base in zip(series, traces[baseline])]
        n = len(series)
        steps = len(series[0])
        mean_ = [sum(s[i] for s in series) / n for i in range(steps)]
        sd = [(sum((s[i] - mean_[i]) ** 2 for s in series) / (n - 1)) ** 0.5
              for i in range(steps)]
        half = [1.96 * x / n ** 0.5 for x in sd]
        m = _rolling(mean_, window)
        h = _rolling(half, window)
        ts = range(steps)
        line, = ax.plot(ts, m, label=name, linewidth=1.4)
        ax.fill_between(ts, [a - b for a, b in zip(m, h)],
                        [a + b for a, b in zip(m, h)],
                        color=line.get_color(), alpha=0.12, linewidth=0)
    ax.axvspan(0, warmup, color="grey", alpha=0.12, label="warm-up")
    if baseline is not None:
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_ylabel(f"queue minus {baseline} ({window}-step avg)")
    else:
        ax.set_ylabel(f"entry queue length ({window}-step avg)")
    ax.set_xlabel("time step")
    ax.set_title(title)
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
