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


def plot_learning_curves(curves, metric, title, ylabel, path, baseline,
                         window=3):
    """One panel per layout: each learner's metric over pre-training
    episodes, minus the baseline strategy on the very same runs (paired),
    as a mean over training sequences with a 95% band. Below zero means
    the learner is beating the baseline.

    Pairing matters: some training runs are simply busier than others, and
    without it that shared noise swamps the learning.

    curves: rows with layout, strategy, test_seed, episode and the metric,
    including rows for the baseline strategy.
    """
    base = {(c["layout"], c["test_seed"], c["episode"]): c[metric]
            for c in curves if c["strategy"] == baseline}
    layouts = sorted({c["layout"] for c in curves})
    learners = sorted({c["strategy"] for c in curves} - {baseline})
    fig, axes = plt.subplots(1, len(layouts), figsize=(5 * len(layouts), 4.5),
                             sharey=True, squeeze=False)
    for ax, layout in zip(axes[0], layouts):
        for name in learners:
            per_ep = {}
            for c in curves:
                if c["layout"] == layout and c["strategy"] == name:
                    key = (layout, c["test_seed"], c["episode"])
                    per_ep.setdefault(c["episode"], []).append(
                        c[metric] - base[key])
            eps = sorted(per_ep)
            means = [sum(per_ep[e]) / len(per_ep[e]) for e in eps]
            halves = []
            for e, m in zip(eps, means):
                v = per_ep[e]
                sd = (sum((x - m) ** 2 for x in v) / (len(v) - 1)) ** 0.5 \
                    if len(v) > 1 else 0.0
                halves.append(1.96 * sd / len(v) ** 0.5)
            m = _rolling(means, window)
            h = _rolling(halves, window)
            line, = ax.plot(eps, m, label=name, linewidth=1.4)
            ax.fill_between(eps, [a - b for a, b in zip(m, h)],
                            [a + b for a, b in zip(m, h)],
                            color=line.get_color(), alpha=0.15, linewidth=0)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_title(layout)
        ax.set_xlabel("pre-training episode")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(ylabel)
    axes[0][-1].legend(fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_headroom(diffs, metric, names, title, path):
    """Headroom chart: one panel per layout, a group of bars per arrival
    rate, one bar per strategy: its % difference from the baseline with the
    95% interval. Solid bars are clear differences (the project's judge);
    faded bars are not.

    diffs: (metric, layout, rate, name) -> (paired_difference result,
    baseline mean), as headroom.report builds it.
    """
    from experiments import judge

    keys = [k for k in diffs if k[0] == metric]
    layouts = sorted({k[1] for k in keys})
    rates = sorted({k[2] for k in keys})
    cols = min(2, len(layouts))
    rows_n = (len(layouts) + cols - 1) // cols
    fig, axes = plt.subplots(rows_n, cols, figsize=(6 * cols, 3.8 * rows_n),
                             sharey=True, squeeze=False)
    width = 0.8 / len(names)
    colours = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for idx, layout in enumerate(layouts):
        ax = axes[idx // cols][idx % cols]
        for i, name in enumerate(names):
            xs, ys, lo, hi, clear = [], [], [], [], []
            for j, rate in enumerate(rates):
                entry = diffs.get((metric, layout, rate, name))
                if entry is None:
                    continue
                d, base = entry
                scale = 100 / base if base else 0.0
                y = d["mean_diff"] * scale
                xs.append(j + (i - (len(names) - 1) / 2) * width)
                ys.append(y)
                lo.append(y - d["ci_lo"] * scale)
                hi.append(d["ci_hi"] * scale - y)
                clear.append(judge(d) == "clear difference")
            colour = colours[i % len(colours)]
            ax.bar(xs, ys, width, yerr=[lo, hi], capsize=2, color=colour)
            for bar, is_clear in zip(ax.patches[-len(xs):], clear):
                if not is_clear:
                    bar.set_alpha(0.35)
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(rates)))
        ax.set_xticklabels([f"rate {r:g}" for r in rates])
        ax.set_title(layout)
        ax.grid(axis="y", alpha=0.3)
    for idx in range(len(layouts), rows_n * cols):
        axes[idx // cols][idx % cols].axis("off")
    for r in range(rows_n):
        axes[r][0].set_ylabel("% vs baseline")
    # legend swatches drawn separately, so they never copy a faded bar
    from matplotlib.patches import Patch
    handles = [Patch(color=colours[i % len(colours)], label=name)
               for i, name in enumerate(names)]
    fig.legend(handles=handles, loc="lower center", ncol=len(names),
               fontsize=8, title="faded = not a clear difference",
               title_fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
