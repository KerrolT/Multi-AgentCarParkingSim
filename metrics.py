"""Saving results, summarising them, and testing differences.

Uses only the standard library, so it works in a plain venv.
"""
import csv
import datetime
import os
import random
import subprocess
from math import fsum
from statistics import mean, stdev

from strategies import current_name


# ---------- saving ----------

def git_version():
    """Short commit hash of the code that produced a result ('+dirty' if
    there are uncommitted changes), or 'nogit' if Git isn't available."""
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here,
                           capture_output=True, text=True, check=True).stdout.strip()
        # results/ is left out: a run's own first CSV is untracked, and
        # would otherwise mark every later file from the same run dirty
        dirty = subprocess.run(["git", "status", "--porcelain", "--", ".",
                                ":(exclude)results"], cwd=here,
                               capture_output=True, text=True, check=True).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "nogit"


def new_run_folder(parent="results"):
    """Creates and returns parent/[yy.mm.dd - hh.mm.ss], e.g.
    results/[26.12.11 - 03.15.42], so each run's files stay together.
    Biggest unit first, so folders list in date order."""
    stamp = datetime.datetime.now().strftime("[%y.%m.%d - %H.%M.%S]")
    path = os.path.join(parent, stamp)
    os.makedirs(path, exist_ok=True)
    return path


def save_rows(rows, label, folder="results"):
    """Writes rows (a list of dicts) to results/<date>_<label>_<commit>.csv
    and returns the path."""
    os.makedirs(folder, exist_ok=True)
    version = git_version()
    stamp = datetime.datetime.now().strftime("%Y-%m-%d_%H%M")
    path = os.path.join(folder, f"{stamp}_{label}_{version.replace('+', '-')}.csv")
    for row in rows:
        row["commit"] = version
    fields = list(rows[0].keys())
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return path


def load_rows(path):
    """Reads a CSV back, turning numeric columns into numbers."""
    rows = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            for key, value in row.items():
                # whole numbers come back as int (seeds, episodes, counts),
                # so loaded rows match the rows a fresh run returns
                try:
                    row[key] = int(value)
                except ValueError:
                    try:
                        row[key] = float(value)
                    except ValueError:
                        pass
            for key in ("strategy", "base"):     # pre-2026-12-21 names
                if isinstance(row.get(key), str):
                    row[key] = current_name(row[key])
            rows.append(row)
    return rows


# ---------- summarising ----------

def bootstrap_ci(values, n_resamples=2000, level=0.95, seed=0):
    """Confidence interval for the mean, by resampling the values with
    replacement. No assumptions about the shape of the data."""
    rng = random.Random(seed)
    n = len(values)
    # fsum(...) / n, not statistics.mean: mean() does exact fraction
    # arithmetic and is ~20x slower here. The two agree to the last bit
    # or two of a float, far below anything that is reported.
    means = sorted(fsum(rng.choices(values, k=n)) / n
                   for _ in range(n_resamples))
    lo = means[int((1 - level) / 2 * n_resamples)]
    hi = means[int((1 + level) / 2 * n_resamples) - 1]
    return lo, hi


def summarise(rows, metric, by=("layout", "strategy")):
    """{(layout, strategy): {n, mean, sd, ci_lo, ci_hi}} for one metric."""
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r[metric])
    out = {}
    for key, values in groups.items():
        lo, hi = bootstrap_ci(values)
        out[key] = {"n": len(values), "mean": mean(values),
                    "sd": stdev(values) if len(values) > 1 else 0.0,
                    "ci_lo": lo, "ci_hi": hi}
    return out


# ---------- comparing two strategies ----------

def paired_difference(rows, metric, layout, a, b, n_perm=10_000, seed=0):
    """How much does strategy b differ from strategy a on this metric?

    Both strategies faced the same seeds, so we compare them seed by seed
    and look at the differences (b minus a). Returns the mean difference,
    its 95% interval, and a p-value from a sign-flip permutation test.
    """
    by_seed = {}
    for r in rows:
        if r["layout"] == layout and r["strategy"] in (a, b):
            by_seed.setdefault(r["seed"], {})[r["strategy"]] = r[metric]
    diffs = [d[b] - d[a] for d in by_seed.values() if a in d and b in d]
    observed = mean(diffs)
    lo, hi = bootstrap_ci(diffs, seed=seed)

    # If the strategies made no difference, the sign of each seed's
    # difference would be arbitrary. Flip signs at random and count how
    # often the result is at least as extreme as the one we saw.
    rng = random.Random(seed)
    rand = rng.random
    n = len(diffs)
    extreme = 0
    for _ in range(n_perm):
        # same random draws in the same order as before; fsum as above
        flipped = fsum([d if rand() < 0.5 else -d for d in diffs]) / n
        if abs(flipped) >= abs(observed) - 1e-12:
            extreme += 1
    p = (extreme + 1) / (n_perm + 1)
    return {"n": len(diffs), "mean_diff": observed, "ci_lo": lo, "ci_hi": hi,
            "p": p}