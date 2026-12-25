"""Rules only, on the larger car park: does selfish parking do harm there?

The settings (environment.LARGE) were picked after exploring other seeds, so
this confirms them on seeds nothing else uses.

  python large_rules.py        100 seeds, a few seconds (needs numba)
"""
import os
from statistics import fmean

from environment import LARGE
from experiments import judge
from fastpool import run_rule
from metrics import new_run_folder, paired_difference, save_rows

RULES = ["nearest_entrance", "own_type_nearest", "random"]
SEEDS = range(5000, 5100)
METRICS = ["queue_wait_late", "drive_to_bay_late", "compact_in_s_late",
           "turned_away_pct_late", "occupancy"]


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    rows = [{"layout": LARGE["layout"], "strategy": name, "seed": seed,
             **{k: r[k] for k in METRICS}}
            for name in RULES for seed in SEEDS
            for r in [run_rule(name, seed, **LARGE)]]
    print("Saved", save_rows(rows, "large_rules",
                             new_run_folder("results/large_rules")))
    print(f"{'':18s}" + "".join(f"{m:>22s}" for m in METRICS))
    for name in RULES:
        print(f"{name:18s}" + "".join(
            f"{fmean(r[m] for r in rows if r['strategy'] == name):22.2f}"
            for m in METRICS))
    for name in ("nearest_entrance", "random"):
        d = paired_difference(rows, "queue_wait_late", LARGE["layout"],
                              "own_type_nearest", name)
        print(f"{name} minus own_type_nearest: queue wait "
              f"{d['mean_diff']:+.2f} [{d['ci_lo']:+.2f}, {d['ci_hi']:+.2f}], "
              f"p={d['p']:.4f}, {judge(d)}")


if __name__ == "__main__":
    main()
