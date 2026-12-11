"""Arrival-rate sweep and multi-seed traces.

At the default arrival rate (0.3) the car park is saturated: the entry queue
sits at its cap and every strategy looks the same, because cars have at most
one free bay to choose from. Sweeping the rate shows where each strategy
starts to break down, and averaging traces over many seeds stops one lucky
or unlucky seed from deciding what the chart looks like.

Run it on its own:  python sweep.py
Each run saves its CSV and charts in results/sweeps/<date>_<time>/.
"""
import os
from concurrent.futures import ProcessPoolExecutor

from metrics import new_run_folder, save_rows, summarise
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


def _run_jobs(jobs, workers=None):
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(_run_one, jobs, chunksize=8))


def run_sweep(layout, rates, seeds, steps=500, label=None, workers=None,
              folder="results"):
    """Every strategy x every arrival rate x every seed on one layout.
    Saves a CSV in folder and returns (rows, path)."""
    jobs = [(name, layout, rate, seed, steps, False)
            for rate in rates for name in STRATEGIES for seed in seeds]
    print(f"  sweeping {len(jobs)} runs on layout '{layout}'...")
    rows = _run_jobs(jobs, workers)
    path = save_rows(rows, label or f"sweep-{layout}", folder)
    return rows, path


def collect_traces(layout, rate, seeds, steps=500, workers=None):
    """{strategy: [trace for each seed]} at one arrival rate."""
    jobs = [(name, layout, rate, seed, steps, True)
            for name in STRATEGIES for seed in seeds]
    traces = {}
    for row in _run_jobs(jobs, workers):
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


def main():
    # save into this project's results/ folder wherever it is run from
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    layout = "proportional"
    rates = [0.15, 0.2, 0.25, 0.3]
    seeds = range(30)

    out = new_run_folder(os.path.join("results", "sweeps"))
    rows, path = run_sweep(layout, rates, seeds, folder=out)
    print(f"Saved {len(rows)} runs to {path}")
    for metric, heading in [("queue_wait", "queue wait (steps)"),
                            ("turned_away_pct", "turned away (%)"),
                            ("drive_to_bay", "drive to bay (steps)"),
                            ("occupancy", "occupancy")]:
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
