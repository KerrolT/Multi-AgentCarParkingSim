"""FastPool must give exactly what DriverPool gives: every metric of every run,
and everything the drivers learned.

  python -m unittest test_fastpool      (the first run also compiles, ~20 s)
"""
import unittest

from drivers import REWARDS, DriverPool
from environment import LAYOUTS
from fastpool import FastPool
from simulation import run_simulation


class TestFastPool(unittest.TestCase):
    def check(self, layout, reward, rate, size, train=3, test=2):
        slow = DriverPool(10_001, reward, size)
        fast = FastPool(10_001, reward, size, layout)
        for i in range(train + test):
            if i == train:
                slow.freeze()
                fast.freeze()
            a = run_simulation(None, 1_000_000 + i, strategy=slow,
                               layout=layout, arrival_rate=rate)
            b = fast.run(1_000_000 + i, arrival_rate=rate)
            self.assertEqual(a, b)
            self.assertEqual([type(v) for v in a.values()],
                             [type(v) for v in b.values()])
        self.assertEqual([d.weights for d in slow.drivers], fast.W.tolist())
        self.assertEqual([d.p for d in slow.drivers], fast.P.tolist())
        self.assertEqual([d.visits for d in slow.drivers],
                         fast.visits.tolist())
        self.assertEqual((slow.visitors, slow.choices, slow.nearest),
                         (fast.visitors, fast.choices, fast.nearest))
        return slow

    def test_every_layout_and_reward(self):
        for layout in LAYOUTS:
            for reward in REWARDS:
                with self.subTest(layout=layout, reward=reward):
                    self.check(layout, reward, rate=0.2, size=100)

    def test_busy_with_too_few_drivers(self):
        """A full queue, and cars whose drivers are all here already."""
        for reward in REWARDS:
            with self.subTest(reward=reward):
                slow = self.check("proportional", reward, rate=0.4, size=30)
                self.assertGreater(slow.visitors, 0)


if __name__ == "__main__":
    unittest.main()
