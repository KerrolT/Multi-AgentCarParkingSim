"""Car learners: train pools of returning drivers, then test them.

Each pool (drivers.py) is trained from scratch on its own series of runs,
then frozen (no exploring, no learning) and tested on runs it never saw. The
rules face the same test runs. One pool is one data point: its test runs are
averaged, because what varies between pools is how the training went.

  python train_drivers.py                  30 pools, 200 training runs, baseline
  python train_drivers.py --quick          4 pools, 40 training runs
  python train_drivers.py --large          the larger car park, 1000 training runs
  python train_drivers.py --large --stay 45-225    shorter stays (sensitivity)
  python train_drivers.py --from latest    redraw the newest run
  python train_drivers.py --rewards selfish,shared --pools 8 --episodes 100

Pools differ only in their reward: selfish, shared or impact (see drivers.py).
Selfish drivers should end up like nearest_entrance: that shows the learner
works. It is not meant to be a good queue wait. Impact pools replay the
simulation for every car. Everything runs on fastpool.py, the compiled twin of
DriverPool and the rules (needs numba).

A reward "matches the rule" if the whole 95% interval of its queue wait is no
more than MARGIN% worse than own_type_nearest (fixed before any runs).
"""
import argparse
import os
from statistics import fmean

import cli
from drivers import LARGE_POOL, REWARDS
from environment import LARGE, LAYOUTS, PARK_TIME
from experiments import judge
from fastpool import FastPool, run_rule
from metrics import (bootstrap_ci, load_rows, new_run_folder,
                     paired_difference, save_rows)
from progress import parallel_map
from training import training_seeds

RATE = 0.2
POOLS = 30
EPISODES = 200
LARGE_EPISODES = 1000            # its signal is weaker (see signal_check.py)
TESTS = 10                       # unseen runs each frozen pool is tested on
LARGE_TESTS_FROM = 10_000        # seeds never used while choosing its settings
# random is a control: on baseline it beats nearest_entrance, so a learner has
# to beat it too before its result counts as something learned
RULES = ["nearest_entrance", "own_type_nearest", "random"]
CURVE_BASE = "nearest_entrance"  # also run on the training runs ...
CURVE_EVERY = 5                  # ... but only every 5th, to save time
METRICS = ["queue_wait_late", "drive_to_bay_late", "compact_in_s_late"]
MARGIN = 5
LABEL = "drivers"
RUN_CSV, CURVES_CSV = f"*_{LABEL}_*.csv", "*_curves_*.csv"


def _run_pool(job):
    """One pool id: a pool per reward, and the rules, all on the same runs.
    The pools go through training together because their random draws are the
    same, so FastPool only has to make them once."""
    layout, rate, stay, pool_id, episodes, rewards = job
    kw, settings, first = dict(arrival_rate=rate), {}, 0
    if layout == LARGE["layout"]:
        kw = {**LARGE, **kw}
        del kw["layout"]
        settings, first = LARGE_POOL, LARGE_TESTS_FROM
    kw["park_time"] = stay
    pools = {r: FastPool(pool_id + 10_000, r, layout=layout, **settings)
             for r in rewards}
    curves = {name: [] for name in [*rewards, CURVE_BASE]}

    def curve(name, episode, r):
        curves[name].append({"layout": layout, "strategy": name,
                             "test_seed": pool_id, "episode": episode,
                             **{m: r[m] for m in METRICS}})

    for i, seed in enumerate(training_seeds(pool_id, episodes)):
        for reward, pool in pools.items():
            result = pool.run(seed, **kw)
            if i % CURVE_EVERY == 0:
                curve(reward, i, result)
        if i % CURVE_EVERY == 0:
            curve(CURVE_BASE, i, run_rule(CURVE_BASE, seed, layout, **kw))

    info = {}
    for reward, pool in pools.items():
        pool.freeze()
        visits = pool.visits.tolist()
        info[reward] = {"min_visits": min(visits),
                        "mean_visits": fmean(visits),
                        "visitors": pool.visitors}
        pool.choices = pool.nearest = 0
    results = {name: [] for name in [*rewards, *RULES]}
    for s in range(first + pool_id * TESTS, first + (pool_id + 1) * TESTS):
        for reward, pool in pools.items():
            results[reward].append(pool.run(s, **kw))
        for name in RULES:
            results[name].append(run_rule(name, s, layout, **kw))
    rows = []
    for name, rs in results.items():
        pool = pools.get(name)
        extra = info.get(name, dict.fromkeys(
            ("min_visits", "mean_visits", "visitors"), -1))
        rows.append({"layout": layout, "rate": rate,
                     "stay": "{}-{}".format(*stay), "strategy": name,
                     "seed": pool_id, "episodes": episodes,
                     **{m: fmean(r[m] for r in rs) for m in METRICS},
                     "nearest_pct": (100 * pool.nearest / max(pool.choices, 1)
                                     if pool else -1),
                     **extra})
    return rows, [c for name in curves for c in curves[name]]


def report(rows, curves, out):
    names = [n for n in dict.fromkeys(r["strategy"] for r in rows)]
    learners = [n for n in names if n not in RULES]
    for layout in sorted({r["layout"] for r in rows}):
        sub = [r for r in rows if r["layout"] == layout]
        print(f"\n{layout}: frozen drivers on unseen runs "
              f"({len({r['seed'] for r in sub})} pools, late window)")
        print(f"{'':18s}" + "".join(f"{m:>20s}" for m in METRICS))
        for n in names:
            print(f"{n:18s}" + "".join(
                f"{fmean(r[m] for r in sub if r['strategy'] == n):20.2f}"
                for m in METRICS))
        for n in learners:
            mine = [r for r in sub if r["strategy"] == n]
            for rule in [r for r in RULES if r in names]:
                d = paired_difference(sub, "queue_wait_late", layout, rule, n)
                base = fmean(r["queue_wait_late"] for r in sub
                             if r["strategy"] == rule)
                lo, hi = (100 * d[k] / base for k in ("ci_lo", "ci_hi"))
                print(f"  {n} vs {rule}: queue wait "
                      f"{100 * d['mean_diff'] / base:+.1f}% "
                      f"[{lo:+.1f}, {hi:+.1f}], p={d['p']:.4f}, {judge(d)}")
            d = paired_difference(sub, "queue_wait_late", layout,
                                  "own_type_nearest", n)
            hi = 100 * d["ci_hi"] / fmean(
                r["queue_wait_late"] for r in sub
                if r["strategy"] == "own_type_nearest")
            print(f"  {n}: {'MATCHES' if hi <= MARGIN else 'does not match'} "
                  f"the rule (interval must stay below +{MARGIN}%)")
            lo, hi = bootstrap_ci([r["nearest_pct"] for r in mine])
            print(f"  {n}: took a nearest bay in "
                  f"{fmean(r['nearest_pct'] for r in mine):.1f}% of choices "
                  f"[{lo:.1f}, {hi:.1f}]")
            print(f"  visits learned from per driver: mean "
                  f"{fmean(r['mean_visits'] for r in mine):.0f}, fewest "
                  f"{min(r['min_visits'] for r in mine)}; cars with no driver "
                  f"free: {sum(r['visitors'] for r in mine)}")

    print("\nTraining, minus nearest_entrance on the same runs "
          "(mean of each fifth of training)")
    n_ep = max(c["episode"] for c in curves) + 1
    base = {(c["layout"], c["test_seed"], c["episode"]): c for c in curves
            if c["strategy"] == CURVE_BASE}
    for layout in sorted({c["layout"] for c in curves}):
        for n in learners:
            for m in METRICS:
                parts = [[] for _ in range(5)]
                for c in curves:
                    if c["layout"] == layout and c["strategy"] == n:
                        b = base[layout, c["test_seed"], c["episode"]]
                        parts[5 * c["episode"] // n_ep].append(c[m] - b[m])
                print(f"  {layout:18s}{n:10s}{m:20s}"
                      + "".join(f"{fmean(p):+8.2f}" for p in parts))

    try:
        from plots import plot_learning_curves
    except ImportError:
        print("\nmatplotlib is not installed, so no charts were drawn.")
        return
    for m, what in (("queue_wait_late", "queue wait"),
                    ("drive_to_bay_late", "drive to bay")):
        print("Chart:", plot_learning_curves(
            curves, m, f"Drivers while training: {what}\n"
            f"minus {CURVE_BASE} on the same runs", f"{what} difference (steps)",
            os.path.join(out, f"drivers_curve_{m}.png"),
            baseline=CURVE_BASE))


def _stay(text):
    """'45-225' -> (45, 225): the shortest and longest stay, in steps."""
    try:
        lo, hi = map(int, text.split("-"))
    except ValueError:
        lo = hi = 0
    if not 0 < lo <= hi:
        raise argparse.ArgumentTypeError(
            f"{text!r} is not shortest-longest, e.g. 45-225")
    return lo, hi


def main(argv=None):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="Train pools of returning drivers.")
    p.add_argument("--quick", action="store_true",
                   help="4 pools, 40 training runs, saved in results/quick/")
    p.add_argument("--from", dest="from_", metavar="FOLDER",
                   help="redraw a saved run: 'latest' or a folder")
    p.add_argument("--layouts", type=cli._names)
    p.add_argument("--large", action="store_true",
                   help="the larger car park, at its own settings")
    p.add_argument("--rewards", type=lambda s: s.split(","), default=REWARDS)
    p.add_argument("--rate", type=float, default=RATE)
    p.add_argument("--stay", type=_stay, metavar="LO-HI",
                   help="shortest and longest stay in steps, e.g. 45-225")
    p.add_argument("--pools", type=int, metavar="N")
    p.add_argument("--episodes", type=int, metavar="N")
    args = p.parse_args(argv)
    parent = cli.results_parent("drivers", args.quick)
    if args.from_:
        run = cli.find_run(args.from_, parent, RUN_CSV, exclude="_curves")
        rows, curves = (
            cli.keep_rows(load_rows(path), layouts=args.layouts) for path in
            (cli.find_csv(run, RUN_CSV, exclude="_curves"),
             cli.find_csv(run, CURVES_CSV)))
        report(rows, curves, cli.chart_folder(run, bool(args.layouts)))
        return
    layouts = ([LARGE["layout"]] if args.large else
               cli.pick(list(LAYOUTS), args.layouts or ["baseline"], "layouts"))
    episodes = args.episodes or (
        40 if args.quick else LARGE_EPISODES if args.large else EPISODES)
    if episodes > 1000:
        p.error("at most 1000 training runs: pools' training seeds are 1000 apart")
    pools = args.pools or (4 if args.quick else POOLS)
    rewards = cli.pick(REWARDS, args.rewards, "rewards")
    rewards = rewards[::-1]             # own impact first in the tables
    stay = args.stay or (LARGE["park_time"] if args.large else PARK_TIME)
    jobs = [(layout, args.rate, stay, i, episodes, rewards)
            for layout in layouts for i in range(pools)]
    FastPool().run(0)       # compile once here, not once in every worker
    rows, curves = [], []
    for r, c in parallel_map(_run_pool, jobs, LABEL):
        rows += r
        curves += c
    # the CSVs list one reward at a time, then the rules
    rank = {name: i for i, name in enumerate(rewards)}
    for table in (rows, curves):
        table.sort(key=lambda r: rank.get(r["strategy"], len(rank)))
    out = new_run_folder(parent)
    print("Saved", save_rows(rows, LABEL, out))
    print("Saved", save_rows(curves, LABEL + "_curves", out))
    report(rows, curves, out)


if __name__ == "__main__":
    main()
