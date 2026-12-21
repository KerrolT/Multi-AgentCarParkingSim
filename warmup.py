"""Warm-up experiment: how much of the learners' gap is just learning cost?

In main.py every learner starts each run knowing nothing, so its results mix
the cost of learning with the quality of what it learned. Here each learner
is also pre-trained on EPISODES separate runs before the test, and tested:

  <name>/cold    fresh learner (as in main.py)
  <name>/warm    pre-trained, keeps learning during the test
  <name>/frozen  pre-trained, then greedy with no updates

The heuristics are run on the same test seeds for comparison. Metrics ending
in _late skip the first WARMUP_STEPS steps, while the empty car park fills.

  python warmup.py                 the full experiment (about 30 min)
  python warmup.py --quick         10 seeds, 10 episodes, split only,
                                   into results/quick/warmup/
  python warmup.py --from latest   redraw the newest run's tables and charts
  python warmup.py --strategies bay_bandit --layouts baseline,split

Each run saves its CSVs and charts in results/warmup/[yy.mm.dd - hh.mm.ss]/.
"""
import os

import cli

from environment import LAYOUTS
from experiments import print_table, print_comparisons
from metrics import new_run_folder, load_rows, save_rows
from progress import parallel_map
from simulation import run_simulation, WARMUP_STEPS
from strategies import STRATEGIES
from training import evaluate_modes, training_seeds

ARRIVAL_RATE = 0.2      # same as main.py
EPISODES = 30           # pre-training runs per learner, per test seed
TEST_SEEDS = 100
QUICK_EPISODES = 10
QUICK_SEEDS = 10
QUICK_LAYOUTS = ["split"]
STEPS = 500
LEARNERS = [n for n, f in STRATEGIES.items() if f(0).learns]
HEURISTICS = [n for n in STRATEGIES if n not in LEARNERS]
BASELINE = "nearest_entrance"


def _curve_row(layout, name, test_seed, episode, result):
    return {"layout": layout, "strategy": name, "test_seed": test_seed,
            "episode": episode,
            **{k: result[k] for k in ("queue_wait_late", "drive_to_bay_late",
                                      "turned_away_late",
                                      "compact_in_s_late")}}


# Each job carries its settings (episodes) rather than reading the module
# constants: worker processes import this module afresh, so a value changed
# in the parent (e.g. by --quick) would never reach them.

def _heuristic_job(job):
    name, layout, seed, episodes = job
    kwargs = dict(layout=layout, steps=STEPS, arrival_rate=ARRIVAL_RATE)
    r = run_simulation(STRATEGIES[name], seed, **kwargs)
    curve = []
    if name == BASELINE:
        # the baseline on the learners' training runs, so the learning
        # curves can be drawn as a paired difference
        curve = [_curve_row(layout, name, seed, i,
                            run_simulation(STRATEGIES[name], s, **kwargs))
                 for i, s in enumerate(training_seeds(seed, episodes))]
    return [{"layout": layout, "strategy": name, "base": name, "mode": "-",
             "seed": seed, **r}], curve


def _learner_job(job):
    name, layout, seed, episodes = job
    results, curve = evaluate_modes(name, layout, seed, episodes,
                                    ARRIVAL_RATE, STEPS)
    rows = [{"layout": layout, "strategy": f"{name}/{mode}", "base": name,
             "mode": mode, "seed": seed, **r} for mode, r in results.items()]
    curve_rows = [_curve_row(layout, name, seed, i, c)
                  for i, c in enumerate(curve)]
    return rows, curve_rows


def _dispatch(job):
    return (_learner_job if job[0] in LEARNERS else _heuristic_job)(job)


def run_warmup(layouts, seeds, folder, episodes=EPISODES, strategies=None,
               workers=None):
    """strategies: names to include (default: all). Saves the test rows and
    the training curves; returns (rows, path, curves, curve_path)."""
    jobs = [(name, layout, seed, episodes) for layout in layouts
            for name in (strategies or STRATEGIES) for seed in seeds]
    # learner jobs are ~episodes times longer: start them first
    jobs.sort(key=lambda j: j[0] not in LEARNERS)
    # each job weighted by the simulations it runs, for an honest estimate
    weights = [episodes + 3 if j[0] in LEARNERS
               else episodes + 1 if j[0] == BASELINE else 1 for j in jobs]
    rows, curves = [], []
    for r, c in parallel_map(_dispatch, jobs, "warm-up", weights, workers):
        rows += r
        curves += c
    rows.sort(key=lambda r: (r["layout"], r["base"], r["mode"], r["seed"]))
    label = f"warmup_rate{ARRIVAL_RATE}_ep{episodes}"
    return (rows, save_rows(rows, label, folder),
            curves, save_rows(curves, label + "_curves", folder))


RUN_CSV = "*_warmup_rate*.csv"          # with exclude="_curves"
CURVES_CSV = "*_warmup_rate*_curves_*.csv"


def main(argv=None):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    args = cli.parse("Warm-up experiment: cold vs pre-trained learners.",
                     f"{QUICK_SEEDS} seeds, {QUICK_EPISODES} episodes, "
                     f"{', '.join(QUICK_LAYOUTS)} only, saved in "
                     "results/quick/warmup/", argv)
    strategies = cli.pick(list(STRATEGIES), args.strategies, "strategy",
                          keep=BASELINE)
    layouts = (cli.pick(list(LAYOUTS), args.layouts, "layout")
               if args.layouts else
               QUICK_LAYOUTS if args.quick else list(LAYOUTS))
    parent = cli.results_parent("warmup", args.quick)

    if args.from_:
        run = cli.find_run(args.from_, parent, RUN_CSV, exclude="_curves")
        keep_s = strategies if args.strategies else None
        keep_l = layouts if args.layouts else None
        rows = cli.keep_rows(load_rows(cli.find_csv(run, RUN_CSV,
                                                    exclude="_curves")),
                             keep_s, keep_l, key="base")
        curves = cli.keep_rows(load_rows(cli.find_csv(run, CURVES_CSV)),
                               keep_s, keep_l)
        if not rows:
            raise SystemExit(f"Nothing in {run} matches those filters.")
        episodes = max(c["episode"] for c in curves) + 1 if curves else 0
        out = cli.chart_folder(run, bool(args.strategies or args.layouts))
        print(f"Redrawing from {run} ({len(rows)} saved test runs, "
              "no simulation)")
        report(rows, curves, episodes, out)
        return

    episodes = QUICK_EPISODES if args.quick else EPISODES
    seeds = range(args.seeds or (QUICK_SEEDS if args.quick else TEST_SEEDS))
    out = new_run_folder(parent)
    learners = [n for n in strategies if n in LEARNERS]
    heuristics = [n for n in strategies if n not in LEARNERS]
    # + episodes: the baseline also runs on the training seeds (paired curves)
    n_runs = len(layouts) * len(seeds) * (
        len(heuristics) + episodes + len(learners) * (episodes + 3))
    print(f"Warm-up experiment: {len(learners)} learners x 3 modes, "
          f"{episodes} pre-training runs, {len(seeds)} test seeds, "
          f"{len(layouts)} layouts ({n_runs} runs)...")
    rows, path, curves, curve_path = run_warmup(layouts, seeds, out, episodes,
                                                strategies)
    print(f"Saved {len(rows)} test runs to {path}")
    print(f"Saved training curves to {curve_path}")
    report(rows, curves, episodes, out)


def report(rows, curves, episodes, out):
    """Tables, comparisons and charts (fresh or reloaded)."""
    n_seeds = len({r["seed"] for r in rows})
    print_table(rows, "queue_wait",
                "queue wait, whole run (steps)")
    print_table(rows, "queue_wait_late",
                f"queue wait after step {WARMUP_STEPS} (steps)")
    print_table(rows, "turned_away_late",
                f"cars turned away after step {WARMUP_STEPS}")
    if "compact_in_s_late" in rows[0]:      # not in runs before 2026-12-20
        print_table(rows, "compact_in_s_late",
                    f"compact cars in standard bays after step "
                    f"{WARMUP_STEPS} (%)")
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
                    f"pre-trained ({episodes} runs), rate {ARRIVAL_RATE}",
                    "steps", os.path.join(out, "warmup_queue_wait_late.png")),
        plot_metric(shown, "queue_wait",
                    f"Queue wait, whole run: cold vs pre-trained, "
                    f"rate {ARRIVAL_RATE}",
                    "steps", os.path.join(out, "warmup_queue_wait.png")),
    ]
    if any(c["strategy"] != BASELINE for c in curves):
        for metric, label in [("queue_wait_late", "queue wait"),
                              ("drive_to_bay_late", "drive to bay")]:
            charts.append(plot_learning_curves(
                curves, metric,
                f"Learning curves: {label} after step {WARMUP_STEPS}, "
                f"minus {BASELINE} on the same runs "
                f"(mean of {n_seeds} training sequences)",
                f"{label} minus {BASELINE} (steps)",
                os.path.join(out, f"learning_curve_{metric}.png"),
                baseline=BASELINE))
    print(f"\nCharts saved in {out}:")
    for c in charts:
        print(f"  {c}")


if __name__ == "__main__":
    main()
