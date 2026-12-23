"""Checks on the pool of returning drivers.

  python -m unittest test_drivers
"""
import copy
import random
import unittest

from drivers import N_FEATURES, Driver, DriverPool
from simulation import Simulation, run_simulation
from strategies import STRATEGIES

KW = dict(layout="baseline", arrival_rate=0.25)


class TestDrivers(unittest.TestCase):
    def test_pool_mix(self):
        pool = DriverPool(1)
        self.assertEqual({t: len(d) for t, d in pool.by_type.items()},
                         {"standard": 60, "compact": 20, "ev": 12, "disabled": 8})

    def test_arrivals_match_other_strategies(self):
        def arrivals(strategy):
            sim = Simulation(None, 5, strategy=strategy, **KW)
            seen = {}
            for _ in range(300):
                sim.arrive()
                for c in sim.cars:
                    seen.setdefault(c.id, (c.type, c.time_left))
                sim.advance()
            return sim.next_id, seen
        n, mine = arrivals(DriverPool(1))
        m, rule = arrivals(STRATEGIES["nearest_entrance"](1))
        self.assertEqual(n, m)
        # queues can differ, so compare the cars both let in
        for i in mine.keys() & rule.keys():
            self.assertEqual(mine[i], rule[i])

    def test_never_in_two_places_and_right_type(self):
        pool = DriverPool(2)
        sim = Simulation(None, 7, strategy=pool, **KW)
        for _ in range(500):
            sim.step()
            here = [(car, d) for car, d in pool.on_site.values()
                    if d is not None and car.state != "gone"]
            self.assertEqual(len({d.id for _, d in here}), len(here))
            for car, d in here:
                self.assertEqual(car.type, d.type)

    def test_one_off_visitor_when_nobody_is_free(self):
        pool = DriverPool(2, size=10)      # far fewer drivers than cars
        run_simulation(None, 7, strategy=pool, **KW)
        self.assertGreater(pool.visitors, 0)

    def test_memory_is_kept_between_runs_and_never_shared(self):
        pool = DriverPool(3)
        run_simulation(None, 1, strategy=pool, **KW)
        first = [d.visits for d in pool.drivers]
        run_simulation(None, 2, strategy=pool, **KW)
        second = [d.visits for d in pool.drivers]
        self.assertTrue(all(b >= a for a, b in zip(first, second)))
        self.assertGreater(sum(second), sum(first))
        self.assertEqual(len({id(d.weights) for d in pool.drivers}), 100)
        before = copy.deepcopy([d.weights for d in pool.drivers])
        pool.drivers[0].learn([1.0] * N_FEATURES, -5)
        changed = [i for i, d in enumerate(pool.drivers)
                   if d.weights != before[i]]
        self.assertEqual(changed, [0])

    def test_frozen_drivers_do_not_learn(self):
        pool = DriverPool(3)
        run_simulation(None, 1, strategy=pool, **KW)
        pool.freeze()
        before = copy.deepcopy([(d.weights, d.visits) for d in pool.drivers])
        run_simulation(None, 2, strategy=pool, **KW)
        self.assertEqual(before, [(d.weights, d.visits) for d in pool.drivers])

    def test_learning_recovers_a_known_reward(self):
        rng = random.Random(0)
        true = [rng.uniform(-5, 5) for _ in range(N_FEATURES)]
        d = Driver(0, "compact", 0, ridge=1e-6)
        for _ in range(60):
            x = [rng.random() for _ in range(N_FEATURES)]
            d.learn(x, sum(a * b for a, b in zip(true, x)))
        for a, b in zip(true, d.weights):
            self.assertAlmostEqual(a, b, places=3)


if __name__ == "__main__":
    unittest.main()
