import random

from environment import COMPATIBLE


class Strategy:
    """Decides which free bay a car heads for.

    To add a new strategy: subclass this, implement choose(), and add it
    to the STRATEGIES dictionary at the bottom of the file.
    """

    def __init__(self, seed=0):
        self.rng = random.Random(seed)    # private random stream

    def choose(self, car, options, cp):
        """car: the car choosing. options: free bays it may use (never empty).
        cp: the car park map. Return one Bay from options."""
        raise NotImplementedError

    # Optional hooks, for strategies that keep state or learn.
    def on_step(self, world): pass
    def on_parked(self, car, bay): pass
    def on_left(self, car, bay): pass


def best_by(options, key):
    """The option with the smallest key (the first one wins ties)."""
    return min(options, key=key)


class NearestEntrance(Strategy):
    def choose(self, car, options, cp):
        return best_by(options, lambda b: cp.distance(car.pos, b.pos))


class NearestExit(Strategy):
    def choose(self, car, options, cp):
        return best_by(options, lambda b: cp.distance(b.pos, cp.exit))


class RandomChoice(Strategy):
    def choose(self, car, options, cp):
        return self.rng.choice(options)


class PreferOwnType(Strategy):
    """Wraps another strategy. Uses a car's own bay type if one is free,
    and only falls back (e.g. compact into standard) when none is."""

    def __init__(self, base, seed=0):
        super().__init__(seed)
        self.base = base

    def choose(self, car, options, cp):
        own_kind = COMPATIBLE[car.type][0]
        own = [b for b in options if b.kind == own_kind]
        return self.base.choose(car, own or options, cp)

    def on_step(self, world): self.base.on_step(world)
    def on_parked(self, car, bay): self.base.on_parked(car, bay)
    def on_left(self, car, bay): self.base.on_left(car, bay)


class LeastUsed(Strategy):
    """Keeps state: spreads cars across bays by how often each was used."""

    def __init__(self, seed=0):
        super().__init__(seed)
        self.uses = {}

    def choose(self, car, options, cp):
        return best_by(options, lambda b: (self.uses.get(b.pos, 0),
                                           cp.distance(car.pos, b.pos)))

    def on_parked(self, car, bay):
        self.uses[bay.pos] = self.uses.get(bay.pos, 0) + 1

class FillFromLeft(Strategy):
    def choose(self, car, options, cp):
        return best_by(options, lambda b: b.pos[1])   # smallest column first

# name -> function that builds a fresh strategy from a seed
STRATEGIES = {
    "nearest_entrance": lambda seed: NearestEntrance(seed),
    "nearest_exit": lambda seed: NearestExit(seed),
    "random": lambda seed: RandomChoice(seed),
    "own_type_first": lambda seed: PreferOwnType(NearestEntrance(seed), seed),
    "least_used": lambda seed: LeastUsed(seed),
    "fill_left": lambda seed: FillFromLeft(seed),
}