"""The viewer's trained drivers must be the ones from the experiments.

  python -m unittest test_trained
"""
import unittest
from statistics import fmean

from drivers import POOL_SIZE
from environment import ALL_LAYOUTS, LARGE
from simulation import run_simulation
from trained import NAMES, load_pool

# queue_wait_late of pool 0 (mean of its 10 test runs), from the saved results
# in results/drivers/[26.12.25 - 20.13.49]/
LARGE_POOL_0 = {
    "drivers_impact": 14.209510509200792,
    "drivers_shared": 14.44268376117245,
    "drivers_selfish": 20.925436105413635,
}


class TestTrained(unittest.TestCase):
    def test_every_pool_loads(self):
        for layout in ALL_LAYOUTS:
            for name in NAMES:
                with self.subTest(layout=layout, name=name):
                    pool = load_pool(name, layout)
                    self.assertTrue(pool.frozen)
                    self.assertEqual(len(pool.drivers), POOL_SIZE)
                    before = [list(d.weights) for d in pool.drivers]
                    run_simulation(None, 0, layout=layout, strategy=pool)
                    self.assertEqual(before, [d.weights for d in pool.drivers])

    def test_same_results_as_the_experiment(self):
        for name, expected in LARGE_POOL_0.items():
            with self.subTest(name=name):
                pool = load_pool(name, "large")
                waits = [run_simulation(None, seed, strategy=pool, **LARGE)
                         ["queue_wait_late"] for seed in range(10_000, 10_010)]
                self.assertAlmostEqual(fmean(waits), expected, places=9)


if __name__ == "__main__":
    unittest.main()
