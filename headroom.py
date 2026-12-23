"""Headroom experiment: can anything beat own_type_nearest?

Runs the lookahead planners (planner.py) beside a few rules, on every
layout and several arrival rates, and compares each against
own_type_nearest with the project's paired bootstrap + permutation test.

  python headroom.py                   30 seeds, all layouts, rates 0.2/0.25/0.3
  python headroom.py --quick           10 seeds, split + reversed_baseline, 0.2/0.3
  python headroom.py --from latest     redraw the newest run's tables and charts
  python headroom.py --layouts split --rates 0.2 --seeds 5
  python headroom.py --samples 16      sampled futures per candidate (default 4)

Saves its CSV in results/headroom/[yy.mm.dd - hh.mm.ss]/.
"""
import argparse
import os

import cli
from environment import LAYOUTS
from experiments import judge
from metrics import new_run_folder, save_rows, load_rows, paired_difference
from planner import PLANNERS
from progress import parallel_map
from simulation import run_simulation
from statistics import fmean
from strategies import STRATEGIES

BASELINE = "own_type_nearest"
RULES = ["own_type_nearest", "nearest_entrance", "least_used"]
NAMES = RULES + list(PLANNERS)
RATES = [0.2, 0.25, 0.3]
SEEDS = 30
QUICK_SEEDS = 10
QUICK_LAYOUTS = ["split", "reversed_baseline"]
QUICK_RATES = [0.2, 0.3]
METRICS = ["queue_wait_late", "drive_to_bay_late", "turned_away_late",
           "compact_in_s_late"]
LABEL = "headroom"
RUN_CSV = f"*_{LABEL}_*.csv"
SAMPLES = 4                 # sampled futures per candidate (lookahead)


def _weight(job):
    """Rough cost of one run, for an honest progress estimate."""
    name, samples = job[0], job[4]
    return {"lookahead": 10 * samples, "lookahead_oracle": 15}.get(name, 1)


def _run_one(job):
    # settings travel in the job: workers never see the parent's globals
    name, layout, seed, rate, samples = job
    extra = {"planned": 0, "deviated": 0}     # same columns in every row
    if name in PLANNERS:
        kw = {"samples": samples} if name == "lookahead" else {}
        planner = PLANNERS[name](seed + 10_000, **kw)  # same stream rule as Simulation
        result = run_simulation(None, seed, layout=layout, arrival_rate=rate,
                                strategy=planner)
        extra = {"planned": planner.decisions, "deviated": planner.deviations}
    else:
        result = run_simulation(STRATEGIES[name], seed, layout=layout,
                                arrival_rate=rate)
    return {"layout": layout, "rate": rate, "strategy": name, "seed": seed,
            "samples": samples if name == "lookahead" else 0,
            **result, **extra}


def report(rows, out=None):
    """Each strategy minus own_type_nearest, per layout and rate. With out,
    also saves a chart per focus metric there (made from the same
    comparisons, so the permutation tests are not run twice)."""
    names = [n for n in NAMES if any(r["strategy"] == n for r in rows)]
    cells = sorted({(r["layout"], r["rate"]) for r in rows})
    diffs = {}          # (metric, layout, rate, name) -> (comparison, base mean)
    for metric in METRICS:
        print(f"\n{metric}: difference from '{BASELINE}' "
              f"(negative = lower than {BASELINE})")
        print(f"{'layout':18s}{'rate':>5s}  {'strategy':18s}{'base':>7s}"
              f"{'diff':>8s}{'%':>7s}   {'95% interval':>16s}{'p':>8s}   verdict")
        print("-" * 98)
        for layout, rate in cells:
            sub = [dict(r, layout=f"{layout}@{rate}") for r in rows
                   if r["layout"] == layout and r["rate"] == rate]
            key = f"{layout}@{rate}"
            base = fmean(r[metric] for r in sub if r["strategy"] == BASELINE)
            for name in names:
                if name == BASELINE:
                    continue
                d = paired_difference(sub, metric, key, BASELINE, name)
                diffs[(metric, layout, rate, name)] = (d, base)
                pct = 100 * d["mean_diff"] / base if base else 0.0
                p = "<0.001" if d["p"] < 0.001 else f"{d['p']:.3f}"
                print(f"{layout:18s}{rate:5.2f}  {name:18s}{base:7.2f}"
                      f"{d['mean_diff']:+8.2f}{pct:+7.1f}   "
                      f"[{d['ci_lo']:+6.2f}, {d['ci_hi']:+6.2f}]{p:>8s}   "
                      f"{judge(d)}")
            print()

    planned = [r for r in rows if r["strategy"] in PLANNERS]
    if planned:
        print("How often the planners overruled own_type_nearest")
        for name in PLANNERS:
            for layout, rate in cells:
                rs = [r for r in planned if r["strategy"] == name
                      and r["layout"] == layout and r["rate"] == rate]
                if rs:
                    dec = sum(r["planned"] for r in rs)
                    dev = sum(r["deviated"] for r in rs)
                    print(f"  {name:18s}{layout:18s}{rate:5.2f}  "
                          f"{dev}/{dec} decisions ({100 * dev / max(dec, 1):.0f}%)")

    if out is not None:
        draw_charts(diffs, [n for n in names if n != BASELINE], out)


CHART_METRICS = [("queue_wait_late", "queue wait (late window)"),
                 ("drive_to_bay_late", "drive to bay (late window)")]


def draw_charts(diffs, names, out):
    try:
        from plots import plot_headroom
    except ImportError:
        print("\nmatplotlib is not installed, so no charts were drawn.")
        print("Run with the project venv:  ../venv/bin/python headroom.py")
        return
    print("\nCharts saved in", out)
    for metric, heading in CHART_METRICS:
        if any(k[0] == metric for k in diffs):
            path = os.path.join(out, f"headroom_{metric}.png")
            plot_headroom(diffs, metric, names,
                          f"{heading}: % difference from {BASELINE} "
                          f"(below 0 = better)", path)
            print(" ", path)


def parse(argv=None):
    p = argparse.ArgumentParser(description="Headroom over own_type_nearest.")
    p.add_argument("--quick", action="store_true",
                   help="10 seeds, split + reversed_baseline, rates 0.2 and 0.3, "
                        "saved in results/quick/headroom/")
    p.add_argument("--from", dest="from_", metavar="FOLDER",
                   help="redraw tables and charts from a saved run: "
                        "'latest' or a folder")
    p.add_argument("--layouts", type=cli._names)
    p.add_argument("--rates", type=lambda s: [float(x) for x in s.split(",")])
    p.add_argument("--seeds", type=int, metavar="N")
    p.add_argument("--samples", type=int, default=SAMPLES,
                   help=f"sampled futures per candidate (default {SAMPLES})")
    return p.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    parent = cli.results_parent("headroom", args.quick)
    if args.from_:
        folder = cli.find_run(args.from_, parent, RUN_CSV)
        path = cli.find_csv(folder, RUN_CSV)
        rows = cli.keep_rows(load_rows(path), layouts=args.layouts)
        print(f"Redrawing from {folder} ({len(rows)} saved runs, no simulation)")
        report(rows, cli.chart_folder(folder, bool(args.layouts)))
        return

    layouts = cli.pick(list(LAYOUTS),
                       args.layouts or (QUICK_LAYOUTS if args.quick else None),
                       "layouts")
    rates = args.rates or (QUICK_RATES if args.quick else RATES)
    n = args.seeds or (QUICK_SEEDS if args.quick else SEEDS)
    jobs = [(name, layout, seed, rate, args.samples) for layout in layouts
            for rate in rates for name in NAMES for seed in range(n)]
    folder = new_run_folder(parent)
    rows = parallel_map(_run_one, jobs, LABEL,
                        weights=[_weight(j) for j in jobs])
    path = save_rows(rows, LABEL, folder)
    print(f"Saved {path}")
    report(rows, folder)


if __name__ == "__main__":
    main()
