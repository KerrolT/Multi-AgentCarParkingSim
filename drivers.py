"""Returning drivers: a pool of independent learners who choose their own bay.

A Car decides once and leaves, so it can't learn from its own past. Here
every car is driven by someone from a fixed pool who comes back run after
run and keeps their own memory. Nothing learned is ever shared.

The pool plugs in as a Strategy, but it decides nothing itself: it only
looks up who is driving and asks them. It is not in STRATEGIES, because it
needs many training runs first (see train_drivers.py).

A driver scores each free bay with their own linear estimate of the reward,
from plain facts: how far the bay is, whether it is a compact bay, how many
standard and compact bays are free, and the queue. No fact says "near is
good" or "this is your own type". The free counts and the queue are the same
for every option, so they are also multiplied by the compact-bay flag:
otherwise they could never change a choice. EV and disabled bays are left out
of the counts because no driver can choose between those and another type.

Rewards so far:
  selfish   minus the driver's own drive time, known on parking
"""
import random

from environment import CAR_TYPES, CAR_WEIGHTS
from strategies import Strategy

POOL_SIZE = 100
N_FEATURES = 9


class Driver:
    """One person: their car type, their weights and what they remember.

    Learns by recursive least squares: after each visit the weights are the
    best (slightly ridge-penalised) fit to all of this driver's visits so
    far. With about one visit per run, that uses each visit far better than
    small gradient steps, and there is no learning rate to tune.
    """

    def __init__(self, driver_id, car_type, seed, epsilon=0.3, half_life=50,
                 ridge=0.1):
        self.id = driver_id
        self.type = car_type
        self.rng = random.Random(seed)
        self.epsilon = epsilon        # chance of trying a random bay ...
        self.half_life = half_life    # ... halved after this many visits
        self.visits = 0               # visits learned from
        self.weights = [0.0] * N_FEATURES
        # inverse of (ridge * I + sum of x x^T)
        self.p = [[1 / ridge if i == j else 0.0 for j in range(N_FEATURES)]
                  for i in range(N_FEATURES)]

    def score(self, x):
        return sum(w * f for w, f in zip(self.weights, x))

    def pick(self, features, explore):
        """Index of the chosen option. Ties are broken at random, so an
        inexperienced driver has no built-in favourite."""
        n = len(features)
        eps = self.epsilon / (1 + self.visits / self.half_life)
        if explore and self.rng.random() < eps:
            return self.rng.randrange(n)
        scores = [self.score(x) for x in features]
        best = max(scores)
        return self.rng.choice([i for i in range(n) if scores[i] == best])

    def learn(self, x, reward):
        px = [sum(a * b for a, b in zip(row, x)) for row in self.p]
        gain = 1 / (1 + sum(a * b for a, b in zip(x, px)))
        error = reward - self.score(x)
        for i in range(N_FEATURES):
            k = gain * px[i]
            self.weights[i] += k * error
            row = self.p[i]
            for j in range(N_FEATURES):
                row[j] -= k * px[j]
        self.visits += 1


class DriverPool(Strategy):
    learns = True

    def __init__(self, seed=0, size=POOL_SIZE):
        super().__init__(seed)          # self.rng: who turns up
        self.drivers = []
        total = sum(CAR_WEIGHTS)
        for car_type, weight in zip(CAR_TYPES, CAR_WEIGHTS):
            for _ in range(round(size * weight / total)):
                i = len(self.drivers)
                self.drivers.append(Driver(i, car_type, f"{seed}/{i}"))
        self.by_type = {t: [d for d in self.drivers if d.type == t]
                        for t in CAR_TYPES}
        self.frozen = False
        self.visitors = 0               # cars with no driver left to match
        self.choices = 0                # choices with more than one distance
        self.nearest = 0                # ... where the nearest was taken
        self.start_episode()

    def start_episode(self):
        """Drivers go home between runs, but keep what they learned."""
        self.on_site = {}               # car id -> (car, driver or None)
        self.pending = {}               # car id -> features of its choice
        self._queue = 0

    def freeze(self):
        self.frozen = True

    def on_step(self, world):
        self._queue = len(world.gate.entry_queue)
        for car_id in [i for i, (car, _) in self.on_site.items()
                       if car.state == "gone"]:
            del self.on_site[car_id]

    def driver_of(self, car):
        """Who drives this car: someone of its type who isn't already here.
        If they all are, a one-off visitor (None) who doesn't learn."""
        if car.id not in self.on_site:
            here = {d.id for _, d in self.on_site.values() if d is not None}
            free = [d for d in self.by_type[car.type] if d.id not in here]
            if not free:
                self.visitors += 1
            self.on_site[car.id] = (car, self.rng.choice(free) if free else None)
        return self.on_site[car.id][1]

    def features(self, car, options, cp):
        free = {"S": 0, "C": 0}
        for b in cp.bays.values():
            if b.kind in free and b.is_free():
                free[b.kind] += 1
        # scaled to roughly 0-1, so the ridge penalty treats them alike
        state = [self._queue / 15, free["S"] / 10, free["C"] / 10]
        reach = cp.rows + cp.cols
        out = []
        for b in options:
            c = 1.0 if b.kind == "C" else 0.0
            out.append([1.0, cp.distance(car.pos, b.pos) / reach, c, *state,
                        *(c * s for s in state)])
        return out

    def choose(self, car, options, cp):
        driver = self.driver_of(car)
        if driver is None:
            return self.rng.choice(options)
        x = self.features(car, options, cp)
        i = driver.pick(x, explore=not self.frozen)
        self.pending[car.id] = x[i]     # a retry replaces the first choice
        near = min(f[1] for f in x)
        if max(f[1] for f in x) > near:
            self.choices += 1
            self.nearest += x[i][1] == near
        return options[i]

    def on_parked(self, car, bay):
        x = self.pending.pop(car.id, None)
        if x is None or self.frozen:
            return
        self.on_site[car.id][1].learn(x, self.reward(car))

    def reward(self, car):
        return -car.search_steps
