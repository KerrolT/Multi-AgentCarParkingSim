from metrics import save_rows, summarise, paired_difference
from simulation import run_simulation

# the metrics shown in tables: (key, heading, better when...)
TABLE_METRICS = [
    ("queue_wait", "queue wait (steps)"),
    ("wait_standard", "standard-car wait"),
    ("turned_away", "cars turned away"),
    ("occupancy", "occupancy"),
]


def run_experiment(strategies, layouts, seeds, label="experiment",
                   folder="results", **kwargs):
    """Every strategy x every layout x every seed. Saves a CSV in folder and
    returns (rows, path)."""
    rows = []
    total = len(strategies) * len(layouts) * len(seeds)
    done = 0
    for layout in layouts:
        for name, factory in strategies.items():
            for seed in seeds:
                result = run_simulation(factory, seed, layout=layout, **kwargs)
                rows.append({"layout": layout, "strategy": name, "seed": seed,
                             **result})
                done += 1
        print(f"  finished layout '{layout}'  ({done}/{total} runs)")
    path = save_rows(rows, label, folder)
    return rows, path


def print_table(rows, metric="queue_wait", heading=None):
    """Mean with 95% interval, one row per layout and strategy."""
    summary = summarise(rows, metric)
    print(f"\n{heading or metric}   (mean, 95% interval of the mean)")
    print(f"{'layout':14s}{'strategy':18s}{'mean':>9s}   {'interval':>18s}")
    print("-" * 61)
    last_layout = None
    for (layout, strategy), s in sorted(summary.items()):
        if last_layout is not None and layout != last_layout:
            print()
        last_layout = layout
        fmt = ".2f" if metric == "occupancy" else ".1f"
        print(f"{layout:14s}{strategy:18s}{s['mean']:9{fmt}}   "
              f"[{s['ci_lo']:{fmt}}, {s['ci_hi']:{fmt}}]")


def judge(d):
    """Plain-language verdict for one paired comparison.

    Many comparisons are made at once, so some will look 'significant' by
    luck. The bar is therefore stricter than the usual 0.05: p below 0.01
    AND an interval that excludes zero. One test passing is 'borderline'.
    """
    interval_clear = d["ci_lo"] > 0 or d["ci_hi"] < 0
    p_clear = d["p"] < 0.01
    if interval_clear and p_clear:
        return "clear difference"
    if interval_clear or d["p"] < 0.05:
        return "borderline"
    return "not clear"


def print_comparisons(rows, metric, baseline, heading=None):
    """Each strategy against a baseline strategy, within each layout."""
    layouts = sorted({r["layout"] for r in rows})
    strategies = sorted({r["strategy"] for r in rows} - {baseline})
    print(f"\n{heading or metric}: difference from '{baseline}' "
          f"(negative = lower than baseline)")
    print(f"{'layout':14s}{'strategy':18s}{'diff':>8s}   {'95% interval':>18s}"
          f"{'p':>9s}   verdict")
    print("-" * 78)
    for layout in layouts:
        for strat in strategies:
            d = paired_difference(rows, metric, layout, baseline, strat)
            verdict = judge(d)
            p_text = "<0.001" if d["p"] < 0.001 else f"{d['p']:.3f}"
            print(f"{layout:14s}{strat:18s}{d['mean_diff']:8.1f}   "
                  f"[{d['ci_lo']:6.1f}, {d['ci_hi']:6.1f}]{p_text:>9s}   {verdict}")
        print()