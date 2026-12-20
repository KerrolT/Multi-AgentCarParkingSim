"""Regression test: fixed-seed fingerprints of every strategy's results.

Each case runs a short simulation and hashes its metrics. If a change to the
code alters any result, even slightly, the hash no longer matches. That is
what you want from a speed-up or a refactor. When a change is SUPPOSED to
alter behaviour, record new fingerprints and commit them with the change:

  python test_regression.py           check (about 2 s)
  python test_regression.py --update  re-record regression_fingerprints.json
"""
import hashlib
import json
import os
import sys
import unittest

from environment import LAYOUTS
from simulation import run_simulation
from strategies import STRATEGIES
from training import evaluate_modes

HERE = os.path.dirname(os.path.abspath(__file__))
FINGERPRINTS = os.path.join(HERE, "regression_fingerprints.json")

SEEDS = (0, 1)
STEPS = 300
ARRIVAL_RATE = 0.2
LEARNERS = [n for n, f in STRATEGIES.items() if f(0).learns]
TRAIN_LAYOUT = "baseline"
TRAIN_EPISODES = 3
TRAIN_STEPS = 200


def fingerprint(result):
    """A short hash of a result dict. Floats are rounded to 9 places so the
    hash does not depend on how a float prints."""
    clean = {k: round(v, 9) if isinstance(v, float) else v
             for k, v in sorted(result.items())}
    return hashlib.sha256(json.dumps(clean).encode()).hexdigest()[:16]


def compute_all():
    prints = {}
    for layout in LAYOUTS:
        for name in STRATEGIES:
            for seed in SEEDS:
                r = run_simulation(STRATEGIES[name], seed, layout=layout,
                                   steps=STEPS, arrival_rate=ARRIVAL_RATE)
                prints[f"{layout}/{name}/seed{seed}"] = fingerprint(r)
    # pre-training, then the warm and frozen copies
    for name in LEARNERS:
        rows, curve = evaluate_modes(name, TRAIN_LAYOUT, 0, TRAIN_EPISODES,
                                     ARRIVAL_RATE, steps=TRAIN_STEPS)
        for mode, r in rows.items():
            prints[f"trained/{name}/{mode}"] = fingerprint(r)
        prints[f"trained/{name}/curve"] = fingerprint(
            {str(i): fingerprint(r) for i, r in enumerate(curve)})
    return prints


class TestRegression(unittest.TestCase):

    def test_fingerprints_match(self):
        if not os.path.exists(FINGERPRINTS):
            self.skipTest("no fingerprints yet: run with --update")
        with open(FINGERPRINTS) as f:
            expected = json.load(f)
        actual = compute_all()
        self.assertEqual(sorted(actual), sorted(expected),
                         "the set of cases changed (a strategy or layout "
                         "was added or removed): run with --update")
        changed = [k for k in expected if actual[k] != expected[k]]
        self.assertEqual(changed, [], f"{len(changed)} results changed")


if __name__ == "__main__":
    if "--update" in sys.argv:
        prints = compute_all()
        with open(FINGERPRINTS, "w") as f:
            json.dump(prints, f, indent=1, sort_keys=True)
            f.write("\n")
        print(f"Recorded {len(prints)} fingerprints in {FINGERPRINTS}")
    else:
        unittest.main()
