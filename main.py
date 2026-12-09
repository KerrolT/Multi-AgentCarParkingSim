from experiments import run_experiment, print_table, print_comparisons, TABLE_METRICS
from environment import LAYOUTS
from simulation import run_simulation
from strategies import STRATEGIES


def main():
    seeds = range(100)
    print("Running experiment...")
    rows, path = run_experiment(STRATEGIES, list(LAYOUTS), seeds,
                                label="strategies-x-layouts")
    print(f"\nSaved {len(rows)} runs to {path}")

    for metric, heading in TABLE_METRICS:
        print_table(rows, metric, heading)

    print_comparisons(rows, "queue_wait", baseline="nearest_entrance",
                      heading="queue wait")

    # Charts (needs matplotlib: pip install matplotlib)
    try:
        from plots import plot_metric, plot_trace, plot_all_traces
    except ImportError:
        print("\nmatplotlib is not installed, so no charts were drawn.")
        print("Install it with:  pip install matplotlib")
        return
    plot_metric(rows, "queue_wait", "Average queue wait", "steps",
                "results/queue_wait.png")
    plot_metric(rows, "turned_away", "Cars turned away per run", "cars",
                "results/turned_away.png")
    one = run_simulation(STRATEGIES["nearest_entrance"], seed=0,
                         layout="baseline", record_trace=True)
    plot_trace(one["trace"], 22, "One run: baseline layout, nearest_entrance",
               "results/trace.png")

    print("Building per-strategy traces...")
    traces = {}
    for name, factory in STRATEGIES.items():
        result = run_simulation(factory, seed=0, layout="baseline",
                                steps=500, record_trace=True)
        traces[name] = result["trace"]
    plot_all_traces(traces, 22,
                    "Queue length over time — all strategies (baseline layout, seed 0)",
                    "results/all_traces.png")
    print("\nCharts saved in results/")


if __name__ == "__main__":
    main()