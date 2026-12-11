import os

from experiments import run_experiment, print_table, print_comparisons, TABLE_METRICS
from environment import LAYOUTS
from metrics import new_run_folder
from strategies import STRATEGIES

# 0.3 saturates the car park (the queue sits at its cap and every strategy
# looks the same), so the main experiment runs where strategies can differ.
# See sweep.py for how results change across arrival rates.
ARRIVAL_RATE = 0.2
TRACE_LAYOUT = "proportional"
TRACE_SEEDS = range(30)


def main():
    # save into this project's results/ folder wherever it is run from
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    out = new_run_folder("results")    # results/<date>_<time>/
    seeds = range(100)
    print(f"Running experiment (arrival rate {ARRIVAL_RATE})...")
    rows, path = run_experiment(STRATEGIES, list(LAYOUTS), seeds,
                                label=f"strategies-x-layouts_rate{ARRIVAL_RATE}",
                                folder=out,
                                arrival_rate=ARRIVAL_RATE)
    print(f"\nSaved {len(rows)} runs to {path}")

    for metric, heading in TABLE_METRICS:
        print_table(rows, metric, heading)

    print_comparisons(rows, "queue_wait", baseline="nearest_entrance",
                      heading="queue wait")

    # Charts (needs matplotlib: pip install matplotlib)
    try:
        from plots import plot_metric, plot_mean_traces
    except ImportError:
        print("\nmatplotlib is not installed, so no charts were drawn.")
        print("Run with the project venv:  ../venv/bin/python main.py")
        return
    from sweep import collect_traces

    charts = [
        plot_metric(rows, "queue_wait",
                    f"Average queue wait (arrival rate {ARRIVAL_RATE})",
                    "steps", os.path.join(out, "queue_wait.png")),
        plot_metric(rows, "turned_away",
                    f"Cars turned away per run (arrival rate {ARRIVAL_RATE})",
                    "cars", os.path.join(out, "turned_away.png")),
    ]

    print(f"\nCollecting traces ({len(TRACE_SEEDS)} seeds per strategy)...")
    traces = collect_traces(TRACE_LAYOUT, ARRIVAL_RATE, TRACE_SEEDS)
    title = (f"Entry queue, mean of {len(TRACE_SEEDS)} seeds "
             f"({TRACE_LAYOUT}, rate {ARRIVAL_RATE})")
    charts.append(plot_mean_traces(traces, title, os.path.join(out, "all_traces.png")))
    charts.append(plot_mean_traces(
        traces, title + " — difference from nearest_entrance",
        os.path.join(out, "trace.png"), baseline="nearest_entrance"))

    print(f"\nCharts saved in {out}:")
    for c in charts:
        print(f"  {c}")


if __name__ == "__main__":
    main()
