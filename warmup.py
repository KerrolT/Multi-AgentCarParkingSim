"""Warm-up experiment: how much of the learners' gap is just learning cost?

In main.py every learner starts each run knowing nothing, so its results mix
the cost of learning with the quality of what it learned. Here each learner
is also pre-trained on EPISODES separate runs before the test, and tested:

  <name>/cold    fresh learner (as in main.py)
  <name>/warm    pre-trained, keeps learning during the test
  <name>/frozen  pre-trained, then greedy with no updates

The heuristics are run on the same test seeds for comparison. Metrics ending
in _late skip the first WARMUP_STEPS steps, while the empty car park fills.

Run it on its own:  python warmup.py
Each run saves its CSVs and charts in results/warmup/[yy.mm.dd - hh.mm.ss]/.
"""
import os

from environment import LAYOUTS
from experiments import print_table, print_comparisons
from metrics import new_run_folder, save_rows
from progress import parallel_map
from simulation import run_simulation, WARMUP_STEPS
from strategies import STRATEGIES
from training import evaluate_modes, training_seeds

ARRIVAL_RATE = 0.2      # same as main.py
EPISODES = 30           # pre-training runs per learner, per test seed
TEST_SEEDS = range(100)
STEPS = 500
LEARNERS = [n for n, f in STRATEGIES.items() if f(0).learns]
HEURISTICS = [n for n in STRATEGIES if n not in LEARNERS]
BASELINE = "nearest_entrance"


def _curve_row(layout, name, test_seed, episode, result):
    return {"layout": layout, "strategy": name, "test_seed": test_seed,
            "episode": episode,
            **{k: result[k] for k in ("queue_wait_late", "drive_to_bay_late",
                                      "turned_away_late")}}


def _heuristic_job(job):
    name, layout, seed = job
    kwargs = dict(layout=layout, steps=STEPS, arrival_rate=ARRIVAL_RATE)
    r = run_simulation(STRATEGIES[name], seed, **kwargs)
    curve = []
    if name == BASELINE:
        # the baseline on the learners' training runs, so the learning
        # curves can be drawn as a paired difference
        curve = [_curve_row(layout, name, seed, i,
                            run_simulation(STRATEGIES[name], s, **kwargs))
                 for i, s in enumerate(training_seeds(seed, EPISODES))]
    return [{"layout": layout, "strategy": name, "base": name, "mode": "-",
             "seed": seed, **r}], curve


def _learner_job(job):
    name, layout, seed = job
    results, curve = evaluate_modes(name, layout, seed, EPISODES,
                                    ARRIVAL_RATE, STEPS)
    rows = [{"layout": layout, "strategy": f"{name}/{mode}", "base": name,
             "mode": mode, "seed": seed, **r} for mode, r in results.items()]
    curve_rows = [_curve_row(layout, name, seed, i, c)
                  for i, c in enumerate(curve)]
    return rows, curve_rows


def _dispatch(job):
    return (_learner_job if job[0] in LEARNERS else _heuristic_job)(job)


def run_warmup(layouts, seeds, folder, workers=None):
    jobs = [(name, layout, seed) for layout in layouts
            for name in STRATEGIES for seed in seeds]
    # learner jobs are ~EPISODES times longer: start them first
    jobs.sort(key=lambda j: j[0] not in LEARNERS)
    # each job weighted by the simulations it runs, for an honest estimate
    weights = [EPISODES + 3 if j[0] in LEARNERS
               else EPISODES + 1 if j[0] == BASELINE else 1 for j in jobs]
    rows, curves = [], []
    for r, c in parallel_map(_dispatch, jobs, "warm-up", weights, workers):
        rows += r
        curves += c
    rows.sort(key=lambda r: (r["layout"], r["base"], r["mode"], r["seed"]))
    label = f"warmup_rate{ARRIVAL_RATE}_ep{EPISODES}"
    return (rows, save_rows(rows, label, folder),
            curves, save_rows(curves, label + "_curves", folder))


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    out = new_run_folder(os.path.join("results", "warmup"))
    layouts = list(LAYOUTS)
    # + EPISODES: the baseline also runs on the training seeds (paired curves)
    n_runs = len(layouts) * len(TEST_SEEDS) * (
        len(HEURISTICS) + EPISODES + len(LEARNERS) * (EPISODES + 3))
    print(f"Warm-up experiment: {len(LEARNERS)} learners x 3 modes, "
          f"{EPISODES} pre-training runs, {len(TEST_SEEDS)} test seeds, "
          f"{len(layouts)} layouts ({n_runs} runs)...")
    rows, path, curves, curve_path = run_warmup(layouts, TEST_SEEDS, out)
    print(f"Saved {len(rows)} test runs to {path}")
    print(f"Saved training curves to {curve_path}")

    print_table(rows, "queue_wait",
                "queue wait, whole run (steps)")
    print_table(rows, "queue_wait_late",
                f"queue wait after step {WARMUP_STEPS} (steps)")
    print_table(rows, "turned_away_late",
                f"cars turned away after step {WARMUP_STEPS}")
    print_comparisons(rows, "queue_wait_late", baseline=BASELINE,
                      heading=f"queue wait after step {WARMUP_STEPS}")

    try:
        from plots import plot_metric, plot_learning_curves
    except ImportError:
        print("\nmatplotlib is not installed, so no charts were drawn.")
        print("Run with the project venv:  ../venv/bin/python warmup.py")
        return
    shown = [r for r in rows if r["strategy"] == BASELINE or r["mode"] != "-"]
    charts = [
        plot_metric(shown, "queue_wait_late",
                    f"Queue wait after step {WARMUP_STEPS}: cold vs "
                    f"pre-trained ({EPISODES} runs), rate {ARRIVAL_RATE}",
                    "steps", os.path.join(out, "warmup_queue_wait_late.png")),
        plot_metric(shown, "queue_wait",
                    f"Queue wait, whole run: cold vs pre-trained, "
                    f"rate {ARRIVAL_RATE}",
                    "steps", os.path.join(out, "warmup_queue_wait.png")),
    ]
    for metric, label in [("queue_wait_late", "queue wait"),
                          ("drive_to_bay_late", "drive to bay")]:
        charts.append(plot_learning_curves(
            curves, metric,
            f"Learning curves: {label} after step {WARMUP_STEPS}, "
            f"minus {BASELINE} on the same runs "
            f"(mean of {len(TEST_SEEDS)} training sequences)",
            f"{label} minus {BASELINE} (steps)",
            os.path.join(out, f"learning_curve_{metric}.png"),
            baseline=BASELINE))
    print(f"\nCharts saved in {out}:")
    for c in charts:
        print(f"  {c}")


if __name__ == "__main__":
    main()
