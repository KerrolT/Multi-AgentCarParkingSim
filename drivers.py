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

Rewards (the only thing that differs between the three kinds of pool):
  selfish   minus the driver's own drive time
  shared    minus everyone's traffic cost in the WINDOW steps after the driver
            is let in: cars queueing + cars driving to a bay each step, plus
            TURNED_AWAY_COST per car turned away
  impact    the shared cost minus what it would have been had this driver
            never come (a "difference reward"). That is found by replaying the
            same future without the car, so it needs a simulator to train in

Drivers learn at the end of each run, not during it. With about one visit per
driver per run that costs them nothing, and it means nobody's behaviour
changes mid-run, so a replay differs from what really happened only by the
missing car. For the same reason every random draw is tied to the car, not to
the order things happen in: removing one car must not reshuffle the others.
"""
import copy
import random

from environment import CAR_TYPES, CAR_WEIGHTS
from strategies import Strategy, TURNED_AWAY_COST

POOL_SIZE = 100
N_FEATURES = 9
WINDOW = 60                 # steps of traffic charged to a choice (signal check)
SCALES = (15, 10)           # queue and free-bay counts are divided by these
# For the larger car park. The signal check there showed that 60 steps is too
# short: cars stay longer, so the harm of a choice takes longer to appear.
LARGE_POOL = dict(window=200, scales=(30, 20))
REWARDS = ["selfish", "shared", "impact"]


class Driver:
    """One person: their car type, their weights and what they remember.

    Learns by recursive least squares: after each visit the weights are the
    best (slightly ridge-penalised) fit to all of this driver's visits so
    far. With about one visit per run, that uses each visit far better than
    small gradient steps, and there is no learning rate to tune.
    """

    def __init__(self, driver_id, car_type, epsilon=0.3, half_life=50,
                 ridge=0.1):
        self.id = driver_id
        self.type = car_type
        self.epsilon = epsilon        # chance of trying a random bay ...
        self.half_life = half_life    # ... halved after this many visits
        self.visits = 0               # visits learned from
        self.weights = [0.0] * N_FEATURES
        # inverse of (ridge * I + sum of x x^T)
        self.p = [[1 / ridge if i == j else 0.0 for j in range(N_FEATURES)]
                  for i in range(N_FEATURES)]

    def score(self, x):
        return sum(w * f for w, f in zip(self.weights, x))

    def pick(self, features, rng, explore):
        """Index of the chosen option. Ties are broken at random, so an
        inexperienced driver has no built-in favourite."""
        n = len(features)
        eps = self.epsilon / (1 + self.visits / self.half_life)
        if explore and rng.random() < eps:
            return rng.randrange(n)
        scores = [self.score(x) for x in features]
        best = max(scores)
        return rng.choice([i for i in range(n) if scores[i] == best])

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

    def __init__(self, seed=0, reward="selfish", size=POOL_SIZE,
                 window=WINDOW, scales=SCALES):
        super().__init__(seed)
        if reward not in REWARDS:
            raise ValueError(f"unknown reward: {reward}")
        self.seed = seed
        self.reward = reward
        self.window = window
        self.scales = scales
        self.drivers = []
        total = sum(CAR_WEIGHTS)
        for car_type, weight in zip(CAR_TYPES, CAR_WEIGHTS):
            for _ in range(round(size * weight / total)):
                self.drivers.append(Driver(len(self.drivers), car_type))
        self.by_type = {t: [d for d in self.drivers if d.type == t]
                        for t in CAR_TYPES}
        self.frozen = False
        self.replaying = False          # True inside a replay
        self.episode = 0
        self.visitors = 0               # cars with no driver left to match
        self.choices = 0                # choices with more than one distance
        self.nearest = 0                # ... where the nearest was taken
        self._new_run()

    def _new_run(self):
        self.on_site = {}               # car id -> (car, driver or None)
        self.visits = {}                # car id -> what to learn from later
        self.traffic = {}               # step -> cars queueing + driving
        self.turned_away = {}           # step -> cars turned away so far
        self._queue = 0

    def start_episode(self):
        """Drivers learn from the run that just ended and go home. What they
        learned stays with them."""
        self._learn_from_run()
        self._new_run()
        self.episode += 1

    def freeze(self):
        self._learn_from_run()
        self._new_run()
        self.frozen = True

    # ---------- during a run ----------

    def on_step(self, world):
        gate = world.gate
        self._queue = len(gate.entry_queue)
        self.traffic[world.t] = self._queue + sum(
            c.state == "to_bay" for c in world.car_park.cars_at.values())
        self.turned_away[world.t] = gate.turned_away
        for car_id in [i for i, (car, _) in self.on_site.items()
                       if car.state == "gone"]:
            del self.on_site[car_id]
        if self.frozen or self.replaying:
            return
        # who the gate is about to let in (the gate asks itself the same
        # question straight after this, so asking here changes nothing)
        gate.sense(world)
        if gate.candidate is not None:
            visit = {"t": world.t, "x": None, "driver": None, "car": None}
            if self.reward == "impact":
                visit["without"] = self.replay(world, gate.candidate.id)
            self.visits[gate.candidate.id] = visit

    def _rng(self, car, what):
        return random.Random(f"{self.seed}/{self.episode}/{car.id}/{what}")

    def driver_of(self, car):
        """Who drives this car: someone of its type who isn't already here.
        If they all are, a one-off visitor (None) who doesn't learn."""
        if car.id not in self.on_site:
            here = {d.id for _, d in self.on_site.values() if d is not None}
            everyone = self.by_type[car.type]
            order = self._rng(car, "who").sample(everyone, len(everyone))
            driver = next((d for d in order if d.id not in here), None)
            self.visitors += driver is None
            self.on_site[car.id] = (car, driver)
        return self.on_site[car.id][1]

    def features(self, car, options, cp):
        free = {"S": 0, "C": 0}
        for b in cp.bays.values():
            if b.kind in free and b.is_free():
                free[b.kind] += 1
        # scaled to roughly 0-1, so the ridge penalty treats them alike
        per_queue, per_free = self.scales
        state = [self._queue / per_queue, free["S"] / per_free,
                 free["C"] / per_free]
        reach = cp.rows + cp.cols
        out = []
        for b in options:
            c = 1.0 if b.kind == "C" else 0.0
            out.append([1.0, cp.distance(car.pos, b.pos) / reach, c, *state,
                        *(c * s for s in state)])
        return out

    def choose(self, car, options, cp):
        driver = self.driver_of(car)
        rng = self._rng(car, "pick")
        if driver is None:
            return rng.choice(options)
        x = self.features(car, options, cp)
        i = driver.pick(x, rng, explore=not self.frozen)
        if not self.frozen and not self.replaying:
            # a second choice (the bay was just taken) replaces the first
            self.visits[car.id].update(x=x[i], driver=driver, car=car)
        near = min(f[1] for f in x)
        if max(f[1] for f in x) > near:
            self.choices += 1
            self.nearest += x[i][1] == near
        return options[i]

    # ---------- replaying ----------

    def replay(self, world, car_id=None):
        """Plays the real future from this moment, without car car_id (or
        unchanged, if None). Returns the traffic cost over the window."""
        cp, gate = world.car_park, world.gate
        # shared, not copied: nothing below changes during a replay
        memo = {id(o): o for o in (self.drivers, self.by_type, self.visits,
                                   cp.road, cp.neighbours, cp._distance_cache)}
        memo.update((id(d), d) for d in self.drivers)
        # logs the replay writes to but nobody reads start empty
        for log, empty in ((self.traffic, {}), (self.turned_away, {}),
                           (gate.admit_log, []), (world.parked_log, [])):
            memo[id(log)] = empty
        sim = copy.deepcopy(world.sim, memo)
        me = sim.strategy
        me.replaying = True
        if car_id is not None:
            car = next(c for c in sim.cars if c.id == car_id)
            sim.cars.remove(car)
            sim.world.gate.entry_queue.remove(car)
        sim.advance()                   # finish the current step
        for _ in range(self.window):
            sim.step()
        return me.window_cost(world.t)

    def window_cost(self, t):
        """Traffic cost of the window (in steps) after step t."""
        end = t + self.window
        return (sum(self.traffic[s] for s in range(t + 1, end + 1))
                + TURNED_AWAY_COST * (self.turned_away[end]
                                      - self.turned_away[t]))

    # ---------- learning ----------

    def _reward(self, visit):
        if self.reward == "selfish":
            return -visit["car"].search_steps
        cost = self.window_cost(visit["t"])
        return -(cost - visit["without"] if self.reward == "impact" else cost)

    def _learn_from_run(self):
        if self.frozen:
            return
        for visit in self.visits.values():
            # every reward skips cars let in too late to see the full window,
            # so all three kinds of driver learn from equally many visits
            if (visit["driver"] is not None
                    and visit["t"] + self.window in self.traffic):
                visit["driver"].learn(visit["x"], self._reward(visit))
