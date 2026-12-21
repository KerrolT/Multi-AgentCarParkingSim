"""Main experiment: every strategy on every layout.

  python main.py                     the full experiment (100 seeds, all layouts)
  python main.py --quick             10 seeds, split only, into results/quick/
  python main.py --from latest       redraw the newest run's tables and charts
  python main.py --strategies bay_bandit,rule_bandit --layouts baseline --seeds 20

Each run saves its CSVs and charts in results/[yy.mm.dd - hh.mm.ss]/.
"""
import os

import cli
from experiments import run_experiment, print_table, print_comparisons, TABLE_METRICS
from environment import LAYOUTS
from metrics import new_run_folder, load_rows, save_rows
from strategies import STRATEGIES

# 0.3 saturates the car park (the queue sits at its cap and every strategy
# looks the same), so the main experiment runs where strategies can differ.
# See sweep.py for how results change across arrival rates.
ARRIVAL_RATE = 0.2
SEEDS = 100
TRACE_LAYOUT = "proportional"
TRACE_SEEDS = 30
BASELINE = "nearest_entrance"
QUICK_SEEDS = 10
QUICK_LAYOUTS = ["split"]

LABEL = f"strategies-x-layouts_rate{ARRIVAL_RATE}"
RUN_CSV = f"*_{LABEL}_*.csv"
TRACES_CSV = "*_traces-*.csv"


def traces_to_rows(traces, layout):
    """{strategy: [trace per seed]} as one CSV row per (strategy, seed),
    holding the queue length at each step (q0, q1, ...)."""
    return [{"layout": layout, "strategy": name, "seed": i,
             **{f"q{p['t']}": p["queue"] for p in trace}}
            for name, runs in traces.items() for i, trace in enumerate(runs)]


def traces_from_rows(rows, strategies=None):
    """The reverse of traces_to_rows: {strategy: [trace per seed]}, keeping
    only the queue length, which is all the trace charts use."""
    traces = {}
    for r in rows:
        if strategies is not None and r["strategy"] not in strategies:
            continue
        steps = sorted((int(k[1:]), v) for k, v in r.items()
                       if k[0] == "q" and k[1:].isdigit())
        traces.setdefault(r["strategy"], []).append(
            [{"t": t, "queue": q} for t, q in steps])
    return traces


def report(rows, traces, trace_layout, out):
    """Tables, comparisons and charts for a set of runs (fresh or reloaded)."""
    for metric, heading in TABLE_METRICS:
        if metric in rows[0]:       # older runs lack newer metrics
            print_table(rows, metric, heading)

    print_comparisons(rows, "queue_wait", baseline=BASELINE,
                      heading="queue wait")

    # Charts (needs matplotlib: pip install matplotlib)
    try:
        from plots import plot_metric, plot_mean_traces
    except ImportError:
        print("\nmatplotlib is not installed, so no charts were drawn.")
        print("Run with the project venv:  ../venv/bin/python main.py")
        return

    charts = [
        plot_metric(rows, "queue_wait",
                    f"Average queue wait (arrival rate {ARRIVAL_RATE})",
                    "steps", os.path.join(out, "queue_wait.png")),
        plot_metric(rows, "turned_away",
                    f"Cars turned away per run (arrival rate {ARRIVAL_RATE})",
                    "cars", os.path.join(out, "turned_away.png")),
    ]
    if traces:
        n = len(next(iter(traces.values())))
        title = (f"Entry queue, mean of {n} seeds "
                 f"({trace_layout}, rate {ARRIVAL_RATE})")
        charts.append(plot_mean_traces(traces, title,
                                       os.path.join(out, "all_traces.png")))
        if BASELINE in traces:
            charts.append(plot_mean_traces(
                traces, title + f" — difference from {BASELINE}",
                os.path.join(out, "trace.png"), baseline=BASELINE))
    else:
        print("\nThis run has no saved traces (runs before 2026-12-20 did not "
              "save them), so the trace charts were not redrawn.")

    print(f"\nCharts saved in {out}:")
    for c in charts:
        print(f"  {c}")


def main(argv=None):
    # save into this project's results/ folder wherever it is run from
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    args = cli.parse("Main experiment: every strategy on every layout.",
                     f"{QUICK_SEEDS} seeds, {', '.join(QUICK_LAYOUTS)} layout "
                     "only, saved in results/quick/", argv)
    strategies = cli.pick(list(STRATEGIES), args.strategies, "strategy",
                          keep=BASELINE)
    layouts = (cli.pick(list(LAYOUTS), args.layouts, "layout")
               if args.layouts else
               QUICK_LAYOUTS if args.quick else list(LAYOUTS))
    parent = cli.results_parent("", args.quick)

    if args.from_:
        run = cli.find_run(args.from_, parent, RUN_CSV)
        rows = cli.keep_rows(load_rows(cli.find_csv(run, RUN_CSV)),
                             strategies if args.strategies else None,
                             layouts if args.layouts else None)
        if not rows:
            raise SystemExit(f"Nothing in {run} matches those filters.")
        trace_path = cli.find_csv(run, TRACES_CSV, required=False)
        trace_rows = load_rows(trace_path) if trace_path else []
        trace_layout = trace_rows[0]["layout"] if trace_rows else None
        traces = traces_from_rows(trace_rows,
                                  strategies if args.strategies else None)
        out = cli.chart_folder(run, bool(args.strategies or args.layouts))
        print(f"Redrawing from {run} ({len(rows)} saved runs, no simulation)")
        report(rows, traces, trace_layout, out)
        return

    n_seeds = args.seeds or (QUICK_SEEDS if args.quick else SEEDS)
    out = new_run_folder(parent)
    print(f"Running experiment (arrival rate {ARRIVAL_RATE}, {n_seeds} seeds, "
          f"{len(strategies)} strategies, {len(layouts)} layouts)...")
    rows, path = run_experiment({n: STRATEGIES[n] for n in strategies},
                                layouts, range(n_seeds), label=LABEL,
                                folder=out, arrival_rate=ARRIVAL_RATE)
    print(f"\nSaved {len(rows)} runs to {path}")

    from sweep import collect_traces
    trace_layout = TRACE_LAYOUT if TRACE_LAYOUT in layouts else layouts[0]
    trace_seeds = range(min(n_seeds, TRACE_SEEDS))
    print(f"\nCollecting traces ({len(trace_seeds)} seeds per strategy, "
          f"{trace_layout})...")
    traces = collect_traces(trace_layout, ARRIVAL_RATE, trace_seeds,
                            strategies=strategies)
    save_rows(traces_to_rows(traces, trace_layout), f"traces-{trace_layout}",
              out)
    report(rows, traces, trace_layout, out)


if __name__ == "__main__":
    main()
