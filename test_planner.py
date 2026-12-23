"""Checks that the lookahead planner's copies are faithful, on every layout.

  python -m unittest test_planner

1. Copying and rolling out must not disturb the real run: a planner only
   allowed the base rule's choice gives exactly the base rule's results.
2. The oracle really sees the future: while the real run follows the base
   rule, the oracle's rollout of the base rule's choice predicts the cost
   that then actually happens, exactly.
"""
import unittest

from environment import LAYOUTS
from planner import LookaheadPlanner
from simulation import Simulation, run_simulation
from strategies import STRATEGIES

SEED, STEPS, RATE, HORIZON = 3, 300, 0.25, 30


class Recorder(LookaheadPlanner):
    """Follows the base rule exactly, but at each decision also records the
    oracle's predicted cost of the base rule's choice."""

    def __init__(self, seed):
        super().__init__(seed, horizon=HORIZON, oracle=True, per_kind=0)
        self.predictions = []          # (step, predicted cost)

    def choose(self, car, options, cp):
        pick = super().choose(car, options, cp)
        if not self.rolling and self._snapshot is not None:
            t = self._snapshot.t
            self.predictions.append(
                (t, self._rollout(car.id, pick.pos, None)))
        return pick


def _cost_after_step(sim):
    driving = sum(c.state == "to_bay" for c in sim.world.car_park.cars_at.values())
    return len(sim.world.gate.entry_queue) + driving


class TestPlanner(unittest.TestCase):
    def test_no_side_effects(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                base = run_simulation(STRATEGIES["own_type_nearest"], SEED,
                                      layout=layout, steps=STEPS,
                                      arrival_rate=RATE)
                planner = Recorder(SEED + 10_000)
                mine = run_simulation(None, SEED, layout=layout, steps=STEPS,
                                      arrival_rate=RATE, strategy=planner)
                self.assertEqual(base, mine)
                self.assertGreater(len(planner.predictions), 20)

    def test_oracle_predicts_the_real_future(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                planner = Recorder(SEED + 10_000)
                sim = Simulation(None, SEED, layout, RATE, strategy=planner)
                cost, turned = [], []
                for _ in range(STEPS):
                    sim.step()
                    cost.append(_cost_after_step(sim))
                    turned.append(sim.world.gate.turned_away)
                checked = 0
                for t, predicted in planner.predictions:
                    end = t + HORIZON - 1
                    if end >= STEPS:
                        continue
                    actual = (sum(cost[t:end + 1])
                              + planner.turned_away_cost
                              * (turned[end] - turned[t]))
                    self.assertEqual(predicted, actual, f"step {t}")
                    checked += 1
                self.assertGreater(checked, 20)


if __name__ == "__main__":
    unittest.main()
