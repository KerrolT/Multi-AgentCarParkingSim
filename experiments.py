from metrics import save_rows, summarise, paired_difference
from progress import Progress, parallel_map
from simulation import run_simulation
from strategies import STRATEGIES

# the metrics shown in tables: (key, heading, better when...)
TABLE_METRICS = [
    ("queue_wait", "queue wait (steps)"),
    ("wait_standard", "standard-car wait"),
    ("turned_away", "cars turned away"),
    ("compact_in_s", "compact cars in standard bays (%)"),
    ("occupancy", "occupancy"),
]


def _run_one(job):
    # strategies are lambdas, which can't be sent to worker processes,
    # so each job carries the strategy's name instead
    name, layout, seed, kwargs = job
    result = run_simulation(STRATEGIES[name], seed, layout=layout, **kwargs)
    return {"layout": layout, "strategy": name, "seed": seed, **result}


def run_experiment(strategies, layouts, seeds, label="experiment",
                   folder="results", workers=None, **kwargs):
    """Every strategy x every layout x every seed. Saves a CSV in folder and
    returns (rows, path).

    Runs in parallel when every strategy is a registered one (looked up by
    name in STRATEGIES); otherwise one at a time. Same rows either way.
    """
    jobs = [(name, layout, seed, kwargs) for layout in layouts
            for name in strategies for seed in seeds]
    if all(STRATEGIES.get(n) is f for n, f in strategies.items()):
        rows = parallel_map(_run_one, jobs, label, workers=workers)
    else:
        rows = []
        bar = Progress(len(jobs), label)
        try:
            for name, layout, seed, kw in jobs:
                result = run_simulation(strategies[name], seed, layout=layout,
                                        **kw)
                rows.append({"layout": layout, "strategy": name, "seed": seed,
                             **result})
                bar.update()
        except BaseException:
            bar.close("failed")
            raise
        bar.close()
    path = save_rows(rows, label, folder)
    return rows, path


def _widths(rows):
    """Column widths that fit the longest layout and strategy names."""
    lw = max([14] + [len(r["layout"]) + 2 for r in rows])
    sw = max([18] + [len(r["strategy"]) + 2 for r in rows])
    return lw, sw


def print_table(rows, metric="queue_wait", heading=None):
    """Mean with 95% interval, one row per layout and strategy."""
    summary = summarise(rows, metric)
    lw, sw = _widths(rows)
    print(f"\n{heading or metric}   (mean, 95% interval of the mean)")
    print(f"{'layout':{lw}s}{'strategy':{sw}s}{'mean':>9s}   {'interval':>18s}")
    print("-" * (lw + sw + 29))
    last_layout = None
    for (layout, strategy), s in sorted(summary.items()):
        if last_layout is not None and layout != last_layout:
            print()
        last_layout = layout
        fmt = ".2f" if metric == "occupancy" else ".1f"
        print(f"{layout:{lw}s}{strategy:{sw}s}{s['mean']:9{fmt}}   "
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
    lw, sw = _widths(rows)
    print(f"\n{heading or metric}: difference from '{baseline}' "
          f"(negative = lower than baseline)")
    print(f"{'layout':{lw}s}{'strategy':{sw}s}{'diff':>8s}   {'95% interval':>18s}"
          f"{'p':>9s}   verdict")
    print("-" * (lw + sw + 46))
    for layout in layouts:
        for strat in strategies:
            d = paired_difference(rows, metric, layout, baseline, strat)
            verdict = judge(d)
            p_text = "<0.001" if d["p"] < 0.001 else f"{d['p']:.3f}"
            print(f"{layout:{lw}s}{strat:{sw}s}{d['mean_diff']:8.1f}   "
                  f"[{d['ci_lo']:6.1f}, {d['ci_hi']:6.1f}]{p_text:>9s}   {verdict}")
        print()