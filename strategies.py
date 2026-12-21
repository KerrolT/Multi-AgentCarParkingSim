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

    learns = False    # True for strategies that improve with experience

    # Optional hooks, for strategies that keep state or learn.
    def start_episode(self):
        """Called at the start of every run. A learner carried over from
        earlier runs (pre-training) must drop anything tied to the old run,
        e.g. car ids, which restart from 0 in every run."""

    def freeze(self):
        """Stop exploring and stop updating: act greedily on what has been
        learned so far. Does nothing for strategies that don't learn."""

    def on_step(self, world): pass
    def on_parked(self, car, bay): pass
    def on_left(self, car, bay): pass


def best_by(options, key):
    """The option with the smallest key (the first one wins ties)."""
    return min(options, key=key)


def parking_reward(car, bay, compact_penalty=0.0):
    """Reward a learner gets when a car leaves its bay.

    Base reward: -search_steps (the car's own drive time). That cannot see
    the cost a compact car in a standard bay puts on the *next* standard
    car, so with compact_penalty > 0 that case loses compact_penalty more.
    compact_penalty=0 gives the original reward exactly.
    """
    reward = -car.search_steps
    if compact_penalty and car.type == "compact" and bay.kind == "S":
        reward -= compact_penalty
    return reward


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

    def start_episode(self): self.base.start_episode()
    def freeze(self): self.base.freeze()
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


# --- Learning strategies ---

class BayBandit(Strategy):
    learns = True

    """Multi-armed bandit: one arm per bay position.

    Maintains a value estimate V[bay_pos] updated via exponential moving
    average each time a car leaves that bay. Reward = -search_steps, so
    bays that are quick to reach accumulate higher values.
    Epsilon decays slowly so the strategy shifts from explore to exploit.
    """

    def __init__(self, seed=0, epsilon=0.25, lr=0.15, compact_penalty=0.0):
        super().__init__(seed)
        self.compact_penalty = compact_penalty
        self.values = {}      # bay_pos -> estimated value (higher = better)
        self.epsilon = epsilon
        self.lr = lr
        self.t = 0
        self.frozen = False

    def freeze(self):
        self.frozen = True

    def choose(self, car, options, cp):
        self.t += 1
        eps = 0.0 if self.frozen else self.epsilon / (1 + self.t / 500)
        if self.rng.random() < eps:
            return self.rng.choice(options)
        return max(options, key=lambda b: self.values.get(b.pos, 0.0))

    def on_left(self, car, bay):
        if self.frozen:
            return
        reward = parking_reward(car, bay, self.compact_penalty)
        old = self.values.get(bay.pos, 0.0)
        self.values[bay.pos] = old + self.lr * (reward - old)


class QLearning(Strategy):
    learns = True

    """Tabular Q-learning.

    State: (car_type, occupancy_bucket, queue_bucket) — 36 possible states.
    Actions: four meta-policies (near-entrance, near-exit, least-used, random)
    that map to actual bay choices. Q-values updated via TD(0) on departure.
    World state is cached each step via on_step since choose() has no world ref.
    """

    _OCC_THRESHOLDS = [0.33, 0.67]
    _QUEUE_THRESHOLDS = [5, 10]

    def __init__(self, seed=0, alpha=0.1, epsilon=0.3, compact_penalty=0.0):
        super().__init__(seed)
        self.compact_penalty = compact_penalty
        self.alpha = alpha
        self.epsilon = epsilon
        self.q = {}           # state -> [Q0, Q1, Q2, Q3]
        self.pending = {}     # car_id -> (state, action_idx)
        self._uses = {}       # bay_pos -> times used (for action 2)
        self._occ = 0
        self._n_bays = 22
        self._queue_len = 0
        self.frozen = False

    def start_episode(self):
        self.pending.clear()

    def freeze(self):
        self.frozen = True
        self.epsilon = 0.0

    def _bucket(self, value, thresholds):
        for i, t in enumerate(thresholds):
            if value < t:
                return i
        return len(thresholds)

    def _state(self, car):
        occ_ratio = self._occ / self._n_bays if self._n_bays else 0
        return (car.type,
                self._bucket(occ_ratio, self._OCC_THRESHOLDS),
                self._bucket(self._queue_len, self._QUEUE_THRESHOLDS))

    def _qvals(self, state):
        if state not in self.q:
            self.q[state] = [0.0, 0.0, 0.0, 0.0]
        return self.q[state]

    def _apply(self, action_idx, car, options, cp):
        if action_idx == 0:
            return min(options, key=lambda b: cp.distance(car.pos, b.pos))
        if action_idx == 1:
            return min(options, key=lambda b: cp.distance(b.pos, cp.exit))
        if action_idx == 2:
            return min(options, key=lambda b: (self._uses.get(b.pos, 0),
                                               cp.distance(car.pos, b.pos)))
        return self.rng.choice(options)

    def on_step(self, world):
        cp = world.car_park
        self._n_bays = len(cp.bays)
        self._occ = cp.occupancy()
        self._queue_len = len(world.gate.entry_queue)

    def choose(self, car, options, cp):
        state = self._state(car)
        qvals = self._qvals(state)
        if self.rng.random() < self.epsilon:
            action_idx = self.rng.randrange(4)
        else:
            action_idx = qvals.index(max(qvals))
        self.pending[car.id] = (state, action_idx)
        return self._apply(action_idx, car, options, cp)

    def on_parked(self, car, bay):
        self._uses[bay.pos] = self._uses.get(bay.pos, 0) + 1

    def on_left(self, car, bay):
        if car.id not in self.pending:
            return
        if self.frozen:
            self.pending.pop(car.id)
            return
        state, action_idx = self.pending.pop(car.id)
        reward = parking_reward(car, bay, self.compact_penalty)
        qvals = self._qvals(state)
        qvals[action_idx] += self.alpha * (reward - qvals[action_idx])


class LinearFA(Strategy):
    learns = True

    """Linear function approximation over (car, bay) feature vectors.

    Features: normalised distance to entrance, distance to exit, type-match
    flag, row occupancy fraction, global occupancy, normalised column index,
    and a constant 1.0 (the bias, on by default since 2026-12-20).
    Score = w · features. Gradient update toward observed reward on departure.

    bias: give the model a constant 1.0 feature (an intercept). Without
    it, type-match (always 1 for every type but compact) stands in for the
    intercept; with all rewards negative its weight goes negative, and that
    pushes compact cars into standard bays. The constant is the same for
    every option, so it never decides a choice by itself: it only gives the
    average reward somewhere to go other than the real features. Pass
    bias=False only to reproduce results from before 2026-12-20.
    """

    N_FEATURES = 6

    def __init__(self, seed=0, alpha=0.02, epsilon=0.2, bias=True,
                 compact_penalty=0.0):
        super().__init__(seed)
        self.compact_penalty = compact_penalty
        self.alpha = alpha
        self.epsilon = epsilon
        self.bias = bias
        self.n_features = self.N_FEATURES + (1 if bias else 0)
        self.weights = [0.0] * self.n_features
        self.pending = {}     # car_id -> feature vector used at choice time
        self._occ = 0
        self._n_bays = 22
        self._row_occ = {}    # row index -> fraction of bays occupied
        self.frozen = False

    def start_episode(self):
        self.pending.clear()

    def freeze(self):
        self.frozen = True
        self.epsilon = 0.0

    def _features(self, car, bay, cp):
        max_d = cp.rows + cp.cols
        return [
            cp.distance(car.pos, bay.pos) / max_d,
            cp.distance(bay.pos, cp.exit) / max_d,
            1.0 if bay.kind == COMPATIBLE[car.type][0] else 0.0,
            self._row_occ.get(bay.pos[0], 0.0),
            self._occ / self._n_bays if self._n_bays else 0.0,
            bay.pos[1] / (cp.cols - 1) if cp.cols > 1 else 0.0,
        ] + ([1.0] if self.bias else [])

    def _score(self, features):
        return sum(w * f for w, f in zip(self.weights, features))

    def on_step(self, world):
        cp = world.car_park
        self._n_bays = len(cp.bays)
        self._occ = cp.occupancy()
        rows = {}
        for pos, bay in cp.bays.items():
            rows.setdefault(pos[0], []).append(bay.occupant is not None)
        self._row_occ = {r: sum(v) / len(v) for r, v in rows.items()}

    def choose(self, car, options, cp):
        if self.rng.random() < self.epsilon:
            chosen = self.rng.choice(options)
            feats = self._features(car, chosen, cp)
        else:
            all_feats = [self._features(car, b, cp) for b in options]
            best_i = max(range(len(options)),
                         key=lambda i: self._score(all_feats[i]))
            chosen = options[best_i]
            feats = all_feats[best_i]
        self.pending[car.id] = feats
        return chosen

    def on_left(self, car, bay):
        if car.id not in self.pending:
            return
        feats = self.pending.pop(car.id)
        if self.frozen:
            return
        error = (parking_reward(car, bay, self.compact_penalty)
                 - self._score(feats))
        for i in range(self.n_features):
            self.weights[i] += self.alpha * error * feats[i]


# name -> function that builds a fresh strategy from a seed
STRATEGIES = {
    "nearest_entrance": lambda seed: NearestEntrance(seed),
    "nearest_exit":     lambda seed: NearestExit(seed),
    "random":           lambda seed: RandomChoice(seed),
    "own_type_nearest": lambda seed: PreferOwnType(NearestEntrance(seed), seed),
    "least_used":       lambda seed: LeastUsed(seed),
    "leftmost_column":  lambda seed: FillFromLeft(seed),
    "bay_bandit":       lambda seed: BayBandit(seed),
    "rule_bandit":      lambda seed: QLearning(seed),
    "linear_bandit":    lambda seed: LinearFA(seed),
}


# Strategy names before 2026-12-21, mapped to the current ones. Saved
# results and older notes and issues use the old names; load_rows and
# --strategies translate them. The renames describe how each strategy works:
# rule_bandit and linear_bandit have no discount term, so they are
# contextual bandits, not Q-learning.
RENAMED = {
    "own_type_first": "own_type_nearest",
    "fill_left":      "leftmost_column",
    "bandit":         "bay_bandit",
    "q_learn":        "rule_bandit",
    "linear_fa":      "linear_bandit",
}


def current_name(name):
    """The current name for a strategy name that may be an old one. Handles
    warm-up labels such as 'bandit/cold' (strategy/mode)."""
    base, sep, mode = name.partition("/")
    return RENAMED.get(base, base) + sep + mode
