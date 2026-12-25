"""Car learners: train pools of returning drivers, then test them.

Each pool (drivers.py) is trained from scratch on its own series of runs,
then frozen (no exploring, no learning) and tested on runs it never saw. The
rules face the same test runs. One pool is one data point: its test runs are
averaged, because what varies between pools is how the training went.

  python train_drivers.py                  30 pools, 200 training runs, baseline
  python train_drivers.py --quick          4 pools, 40 training runs
  python train_drivers.py --from latest    redraw the newest run
  python train_drivers.py --rewards selfish,shared --pools 8 --episodes 100

Pools differ only in their reward: selfish, shared or impact (see drivers.py).
Selfish drivers should end up like nearest_entrance: that shows the learner
works. It is not meant to be a good queue wait. Impact pools replay the
simulation for every car, so they train several times slower. Pools run on
FastPool, the compiled twin of DriverPool (needs numba).

A reward "matches the rule" if the whole 95% interval of its queue wait is no
more than MARGIN% worse than own_type_nearest (fixed before any runs).
"""
import argparse
import os
from statistics import fmean

import cli
from drivers import REWARDS
from environment import LAYOUTS
from experiments import judge
from fastpool import FastPool
from metrics import (bootstrap_ci, load_rows, new_run_folder,
                     paired_difference, save_rows)
from progress import parallel_map
from simulation import run_simulation
from strategies import STRATEGIES
from training import training_seeds

RATE = 0.2
POOLS = 30
EPISODES = 200
TESTS = 10                       # unseen runs each frozen pool is tested on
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
    """One pool with one reward, or (reward "rules") the rules on that pool's
    runs, so every reward is compared on the same ones."""
    layout, rate, pool_id, episodes, reward = job
    kw = dict(layout=layout, arrival_rate=rate)
    learner = reward != "rules"
    pool = (FastPool(pool_id + 10_000, reward, layout=layout) if learner
            else None)
    curves = []

    def curve(name, episode, r):
        curves.append({"layout": layout, "strategy": name,
                       "test_seed": pool_id, "episode": episode,
                       **{m: r[m] for m in METRICS}})

    for i, seed in enumerate(training_seeds(pool_id, episodes)):
        if learner:
            result = pool.run(seed, arrival_rate=rate)
            if i % CURVE_EVERY == 0:
                curve(reward, i, result)
        elif i % CURVE_EVERY == 0:
            curve(CURVE_BASE, i,
                  run_simulation(STRATEGIES[CURVE_BASE], seed, **kw))

    seeds = range(pool_id * TESTS, (pool_id + 1) * TESTS)
    if learner:
        visitors = pool.visitors
        pool.freeze()
        visits = pool.visits.tolist()
        pool.choices = pool.nearest = 0
        results = {reward: [pool.run(s, arrival_rate=rate) for s in seeds]}
    else:
        results = {name: [run_simulation(STRATEGIES[name], s, **kw)
                          for s in seeds] for name in RULES}
    rows = []
    for name, rs in results.items():
        mine = learner
        rows.append({"layout": layout, "rate": rate, "strategy": name,
                     "seed": pool_id, "episodes": episodes,
                     **{m: fmean(r[m] for r in rs) for m in METRICS},
                     "nearest_pct": (100 * pool.nearest / max(pool.choices, 1)
                                     if mine else -1),
                     "min_visits": min(visits) if mine else -1,
                     "mean_visits": fmean(visits) if mine else -1,
                     "visitors": visitors if mine else -1})
    return rows, curves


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


def main(argv=None):
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    p = argparse.ArgumentParser(description="Train pools of returning drivers.")
    p.add_argument("--quick", action="store_true",
                   help="4 pools, 40 training runs, saved in results/quick/")
    p.add_argument("--from", dest="from_", metavar="FOLDER",
                   help="redraw a saved run: 'latest' or a folder")
    p.add_argument("--layouts", type=cli._names)
    p.add_argument("--rewards", type=lambda s: s.split(","), default=REWARDS)
    p.add_argument("--rate", type=float, default=RATE)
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
    layouts = cli.pick(list(LAYOUTS), args.layouts or ["baseline"], "layouts")
    episodes = args.episodes or (40 if args.quick else EPISODES)
    pools = args.pools or (4 if args.quick else POOLS)
    rewards = cli.pick(REWARDS, args.rewards, "rewards")
    # slowest first, so no worker is left with a long job at the end
    jobs = [(layout, args.rate, i, episodes, reward)
            for reward in [*reversed(rewards), "rules"]
            for layout in layouts for i in range(pools)]
    weights = [{"impact": 4, "rules": 4}.get(j[-1], 1) for j in jobs]
    FastPool().run(0)       # compile once here, not once in every worker
    rows, curves = [], []
    for r, c in parallel_map(_run_pool, jobs, LABEL, weights):
        rows += r
        curves += c
    out = new_run_folder(parent)
    print("Saved", save_rows(rows, LABEL, out))
    print("Saved", save_rows(curves, LABEL + "_curves", out))
    report(rows, curves, out)


if __name__ == "__main__":
    main()
