"""Arrival-rate sweep and multi-seed traces.

At the default arrival rate (0.3) the car park is saturated: the entry queue
sits at its cap and every strategy looks the same, because cars have at most
one free bay to choose from. Sweeping the rate shows where each strategy
starts to break down, and averaging traces over many seeds stops one lucky
or unlucky seed from deciding what the chart looks like.

  python sweep.py                  the full sweep (30 seeds, proportional)
  python sweep.py --quick          10 seeds, into results/quick/sweeps/
  python sweep.py --from latest    redraw the newest sweep's tables and charts
  python sweep.py --layouts split --strategies bay_bandit,least_used

Each run saves its CSV and charts in results/sweeps/[yy.mm.dd - hh.mm.ss]/.
"""
import os

import cli
from metrics import new_run_folder, load_rows, save_rows, summarise
from progress import parallel_map
from simulation import run_simulation
from strategies import STRATEGIES


def _run_one(job):
    # strategies are lambdas, which can't be sent to worker processes,
    # so each job carries the strategy's name instead
    name, layout, rate, seed, steps, record_trace = job
    result = run_simulation(STRATEGIES[name], seed, layout=layout,
                            steps=steps, arrival_rate=rate,
                            record_trace=record_trace)
    return {"layout": layout, "strategy": name, "arrival_rate": rate,
            "seed": seed, **result}


def _run_jobs(jobs, workers=None, label="runs"):
    return parallel_map(_run_one, jobs, label, workers=workers)


def run_sweep(layout, rates, seeds, steps=500, label=None, workers=None,
              folder="results", strategies=None):
    """Every strategy x every arrival rate x every seed on one layout.
    Saves a CSV in folder and returns (rows, path).
    strategies: names to include (default: all)."""
    jobs = [(name, layout, rate, seed, steps, False)
            for rate in rates for name in (strategies or STRATEGIES)
            for seed in seeds]
    rows = _run_jobs(jobs, workers, label=f"sweep ({layout})")
    path = save_rows(rows, label or f"sweep-{layout}", folder)
    return rows, path


def collect_traces(layout, rate, seeds, steps=500, workers=None,
                   strategies=None):
    """{strategy: [trace for each seed]} at one arrival rate.
    strategies: names to include (default: all)."""
    jobs = [(name, layout, rate, seed, steps, True)
            for name in (strategies or STRATEGIES) for seed in seeds]
    traces = {}
    for row in _run_jobs(jobs, workers, label="traces"):
        traces.setdefault(row["strategy"], []).append(row["trace"])
    return traces


def print_sweep_table(rows, metric, heading=None):
    summary = summarise(rows, metric, by=("strategy", "arrival_rate"))
    rates = sorted({k[1] for k in summary})
    strategies = sorted({k[0] for k in summary})
    print(f"\n{heading or metric}  (mean over seeds)")
    print(f"{'strategy':18s}" + "".join(f"{'rate ' + str(r):>11s}" for r in rates))
    print("-" * (18 + 11 * len(rates)))
    fmt = ".2f" if metric == "occupancy" else ".1f"
    for s in strategies:
        print(f"{s:18s}" + "".join(f"{summary[(s, r)]['mean']:11{fmt}}"
                                   for r in rates))


LAYOUT = "proportional"
RATES = [0.15, 0.2, 0.25, 0.3]
SEEDS = 30
QUICK_SEEDS = 10
RUN_CSV = "*_sweep-*.csv"


def main(argv=None):
    # save into this project's results/ folder wherever it is run from
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    from environment import LAYOUTS
    args = cli.parse("Arrival-rate sweep on one layout.",
                     f"{QUICK_SEEDS} seeds, saved in results/quick/sweeps/",
                     argv)
    strategies = cli.pick(list(STRATEGIES), args.strategies, "strategy")
    parent = cli.results_parent("sweeps", args.quick)

    if args.from_:
        run = cli.find_run(args.from_, parent, RUN_CSV)
        rows = cli.keep_rows(load_rows(cli.find_csv(run, RUN_CSV)),
                             strategies if args.strategies else None)
        if not rows:
            raise SystemExit(f"Nothing in {run} matches those filters.")
        layout = rows[0]["layout"]
        out = cli.chart_folder(run, bool(args.strategies))
        print(f"Redrawing from {run} ({len(rows)} saved runs, no simulation)")
        report(rows, layout, out)
        return

    layouts = cli.pick(list(LAYOUTS), args.layouts, "layout") \
        if args.layouts else [LAYOUT]
    if len(layouts) != 1:
        raise SystemExit("A sweep runs on one layout: give one with --layouts.")
    layout = layouts[0]
    seeds = range(args.seeds or (QUICK_SEEDS if args.quick else SEEDS))
    out = new_run_folder(parent)
    rows, path = run_sweep(layout, RATES, seeds, folder=out,
                           strategies=strategies)
    print(f"Saved {len(rows)} runs to {path}")
    report(rows, layout, out)


def report(rows, layout, out):
    """Tables and charts for a sweep (fresh or reloaded)."""
    for metric, heading in [("queue_wait", "queue wait (steps)"),
                            ("turned_away_pct", "turned away (%)"),
                            ("drive_to_bay", "drive to bay (steps)"),
                            ("compact_in_s", "compact cars in standard bays (%)"),
                            ("occupancy", "occupancy")]:
        if metric in rows[0]:       # older runs lack newer metrics
            print_sweep_table(rows, metric, heading)

    try:
        from plots import plot_sweep
    except ImportError:
        print("\nmatplotlib is not installed, so no charts were drawn.")
        print("Run with the project venv:  ../venv/bin/python sweep.py")
        return
    charts = [
        plot_sweep(rows, "queue_wait", f"Queue wait vs arrival rate ({layout})",
                   "mean queue wait (steps)", os.path.join(out, "sweep_queue_wait.png")),
        plot_sweep(rows, "turned_away_pct",
                   f"Cars turned away vs arrival rate ({layout})",
                   "turned away (%)", os.path.join(out, "sweep_turned_away.png")),
        plot_sweep(rows, "drive_to_bay",
                   f"Drive to bay vs arrival rate ({layout})",
                   "mean steps from entrance to bay",
                   os.path.join(out, "sweep_drive_to_bay.png")),
        plot_sweep(rows, "occupancy", f"Occupancy vs arrival rate ({layout})",
                   "fraction of bays occupied", os.path.join(out, "sweep_occupancy.png")),
    ]
    print("\nCharts saved:")
    for c in charts:
        print(f"  {c}")


if __name__ == "__main__":
    main()
