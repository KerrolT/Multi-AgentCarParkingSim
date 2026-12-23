"""Checks that the signal check's replays are faithful, on every layout.

  python -m unittest test_signal_check

1. Probing must not disturb the real run.
2. Replaying the bay the car really took must give the traffic cost that
   then actually happens, exactly.
"""
import unittest

from environment import LAYOUTS
from signal_check import BEHAVIOURS, HORIZONS, Probe
from simulation import Simulation, run_simulation
from strategies import STRATEGIES

SEED, RATE, STEPS = 3, 0.25, 400
H = HORIZONS[0]


class TestSignalCheck(unittest.TestCase):
    def test_no_side_effects(self):
        for layout in LAYOUTS:
            for name in BEHAVIOURS:
                with self.subTest(layout=layout, behaviour=name):
                    kw = dict(layout=layout, steps=STEPS, arrival_rate=RATE)
                    base = run_simulation(STRATEGIES[name], SEED, **kw)
                    probe = Probe(SEED + 10_000, STRATEGIES[name](SEED + 10_000))
                    self.assertEqual(
                        base, run_simulation(None, SEED, strategy=probe, **kw))
                    self.assertTrue(probe.records)

    def test_replay_matches_reality(self):
        checked = 0
        cases = [(layout, name, seed) for layout in LAYOUTS
                 for name in ("own_type_nearest", "nearest_entrance")
                 for seed in (SEED, SEED + 1, SEED + 2)]
        for layout, name, seed in cases:
            probe = Probe(seed + 10_000, STRATEGIES[name](seed + 10_000))
            sim = Simulation(None, seed, layout, RATE, strategy=probe)
            cost, turned, took = [], [], {}
            for _ in range(STEPS):
                sim.step()
                driving = sum(c.state == "to_bay" for c in
                              sim.world.car_park.cars_at.values())
                cost.append(sim.queue_length + driving)
                turned.append(sim.world.gate.turned_away)
                for c in sim.cars:
                    if c.bay is not None:
                        took[c.id] = c.bay.kind
            for r in probe.records:
                t, end = r["t"], r["t"] + H - 1
                if end >= STEPS or r["car"] not in took:
                    continue
                # both rules take the nearest bay of the type they pick
                actual = (sum(cost[t:end + 1]) + probe.turned_away_cost
                          * (turned[end] - turned[t]))
                with self.subTest(layout=layout, behaviour=name, seed=seed, t=t):
                    self.assertEqual(r[f"cost_{took[r['car']]}_{H}"], actual)
                checked += 1
        self.assertGreater(checked, 40)


if __name__ == "__main__":
    unittest.main()
