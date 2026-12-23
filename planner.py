"""Lookahead planner: a measuring stick for how much better than a rule a
strategy could do. Not a learner, and not registered in STRATEGIES (it is
far slower than everything there, and main/warm-up runs stay unchanged).

At each bay decision it copies the whole simulation, tries each candidate
bay in the copy, plays the copy forward with a base rule, and picks the
candidate whose future costs least. Cost is the traffic cost the
traffic-reward learners use: cars queueing + cars driving each step, plus
TURNED_AWAY_COST per car turned away.

Two ways to see the future:
  sampled  future arrivals are drawn from fresh random streams (the same
           ones for every candidate, so they are compared on equal terms).
           It still knows how long parked cars will stay. Fair-ish.
  oracle   future arrivals are the run's real ones. An optimistic bound:
           no real strategy can know them.

Policy improvement by rollout: picking the best candidate by playing on
with the base rule should do at least as well as the base rule itself,
up to sampling noise and the horizon. So if this does not clearly beat
own_type_nearest, there is little left to gain over it.
"""
import copy
import random

from strategies import (Strategy, NearestEntrance, PreferOwnType,
                        TURNED_AWAY_COST)


class LookaheadPlanner(Strategy):
    def __init__(self, seed=0, base=None, horizon=60, samples=4, per_kind=3,
                 oracle=False, turned_away_cost=TURNED_AWAY_COST):
        super().__init__(seed)
        self.seed = seed
        self.base = base or PreferOwnType(NearestEntrance(seed), seed)
        self.horizon = horizon        # steps played forward per candidate
        self.samples = samples        # sampled futures per candidate
        self.per_kind = per_kind      # nearest bays of each kind tried
        self.oracle = oracle
        self.turned_away_cost = turned_away_cost
        self.rolling = False          # True inside a copy: act as base rule
        self.forced = {}              # car id -> bay pos, used when rolling
        self._snapshot = None         # copy of the sim at this step's on_step
        self._made = {}               # decisions made so far this step
        self.decisions = 0            # decisions that were actually planned
        self.deviations = 0           # ... where it overruled the base rule

    def on_step(self, world):
        if self.rolling:
            return
        self._made = {}
        self._snapshot = None
        if self._decision_possible(world):
            self._snapshot = self._copy(world.sim)

    @staticmethod
    def _decision_possible(world):
        if world.gate.entry_queue:
            return True
        return any(c.state == "to_bay" and c.bay is None
                   for c in world.car_park.cars_at.values())

    def _copy(self, sim):
        # leave the previous snapshot out of the copy, or copies nest
        held, self._snapshot = self._snapshot, None
        try:
            return copy.deepcopy(sim)
        finally:
            self._snapshot = held

    def choose(self, car, options, cp):
        if self.rolling:
            pos = self.forced.get(car.id)
            for b in options:
                if b.pos == pos:
                    return b
            return self.base.choose(car, options, cp)

        default = self.base.choose(car, options, cp)
        candidates = self._candidates(car, options, cp, default)
        pick = default
        if len(candidates) > 1 and self._snapshot is not None:
            pick = self._plan(car, candidates)
            self.decisions += 1
            self.deviations += pick is not default
        self._made[car.id] = pick.pos
        return pick

    def _candidates(self, car, options, cp, default):
        """The base rule's choice first (so ties keep it), then the nearest
        few bays of each kind."""
        by_kind = {}
        for b in sorted(options, key=lambda b: cp.distance(car.pos, b.pos)):
            by_kind.setdefault(b.kind, []).append(b)
        out = [default]
        for bays in by_kind.values():
            out += [b for b in bays[:self.per_kind] if b is not default]
        return out

    def _plan(self, car, candidates):
        t = self._snapshot.t
        n_samples = 1 if self.oracle else self.samples
        totals = [0.0] * len(candidates)
        for k in range(n_samples):
            stream = None if self.oracle else (self.seed, t, k)
            for i, bay in enumerate(candidates):
                totals[i] += self._rollout(car.id, bay.pos, stream)
        best = min(range(len(candidates)), key=lambda i: totals[i])
        return candidates[best]

    def _rollout(self, car_id, bay_pos, stream):
        sim = copy.deepcopy(self._snapshot)
        me = sim.strategy
        me.rolling = True
        me.forced = {**self._made, car_id: bay_pos}
        if stream is not None:
            sim.rng = random.Random(hash(stream))
        gate = sim.world.gate
        turned = gate.turned_away
        cost = 0.0
        sim.advance()               # finish the current step
        for step in range(self.horizon):
            if step:
                sim.step()
            driving = sum(c.state == "to_bay"
                          for c in sim.world.car_park.cars_at.values())
            cost += len(gate.entry_queue) + driving
        cost += self.turned_away_cost * (gate.turned_away - turned)
        return cost


PLANNERS = {
    "lookahead":        lambda seed, **kw: LookaheadPlanner(seed, **kw),
    "lookahead_oracle": lambda seed, **kw: LookaheadPlanner(seed, oracle=True, **kw),
}
