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



# --- Traffic-cost learners (2026-12-21) ---

SHAPED_PENALTY = 20         # compact_penalty of the hand-shaped (_shaped) arm
TURNED_AWAY_COST = 60       # car-steps charged per turned-away car (about one
                            # mean park time), so turning cars away never pays


class TrafficCost:
    """Measures the traffic the whole car park is causing, step by step.

    Each step costs (cars in the entry queue) + (cars driving to a bay),
    plus TURNED_AWAY_COST for each car turned away at a full queue. Summed
    over a run, the first two are total queue wait + total drive time: the
    measured objective, not a rule about which bay to pick. take() returns
    the cost since the last call and starts a new count.
    """

    def __init__(self, turned_away_cost=TURNED_AWAY_COST):
        self.turned_away_cost = turned_away_cost
        self.reset()

    def reset(self):
        self.cost = 0.0
        self._turned_away = None

    def on_step(self, world):
        gate = world.gate
        driving = sum(c.state == "to_bay" for c in world.car_park.cars_at.values())
        self.cost += len(gate.entry_queue) + driving
        if self._turned_away is not None:
            self.cost += self.turned_away_cost * (gate.turned_away - self._turned_away)
        self._turned_away = gate.turned_away

    def take(self):
        cost, self.cost = self.cost, 0.0
        return cost


class TypeBandit(BayBandit):
    """Bandit with one value per (car type, bay) instead of per bay, so it
    can tell a compact car's choice from a standard car's.

    reward="drive": updated on departure toward parking_reward (drive time,
    minus compact_penalty if given). reward="traffic": a choice is charged
    the traffic cost from that choice until the next car's choice. A bandit
    has no state or next step, so it cannot look further ahead than that.
    """

    def __init__(self, seed=0, epsilon=0.25, lr=0.15, compact_penalty=0.0,
                 reward="drive", turned_away_cost=TURNED_AWAY_COST):
        super().__init__(seed, epsilon, lr, compact_penalty)
        self.reward = reward
        self.meter = TrafficCost(turned_away_cost)
        self._pending = None    # (car id, value key) of the latest choice

    def start_episode(self):
        self._settle()
        self.meter.reset()

    def _settle(self):
        """Traffic mode: charge the latest choice with the cost since it."""
        if self._pending is not None and not self.frozen:
            key = self._pending[1]
            old = self.values.get(key, 0.0)
            self.values[key] = old + self.lr * (-self.meter.take() - old)
        self._pending = None

    def on_step(self, world):
        if self.reward == "traffic":
            self.meter.on_step(world)

    def choose(self, car, options, cp):
        if self.reward == "traffic" and (self._pending is None or self._pending[0] != car.id):
            self._settle()
        self.t += 1
        eps = 0.0 if self.frozen else self.epsilon / (1 + self.t / 500)
        if self.rng.random() < eps:
            bay = self.rng.choice(options)
        else:
            bay = max(options, key=lambda b: self.values.get((car.type, b.pos), 0.0))
        if self.reward == "traffic":
            self._pending = (car.id, (car.type, bay.pos))
        return bay

    def on_left(self, car, bay):
        if self.frozen or self.reward != "drive":
            return
        key = (car.type, bay.pos)
        target = parking_reward(car, bay, self.compact_penalty)
        old = self.values.get(key, 0.0)
        self.values[key] = old + self.lr * (target - old)


class TrafficQLearning(Strategy):
    """Q-learning with a discount factor, rewarded by the traffic cost.

    One decision per arriving car. A decision is charged the traffic cost
    until the next car's decision, and bootstraps from that next decision:
        Q(s,a) += alpha * (-cost + gamma * max_a' Q(s',a') - Q(s,a))
    so a choice that causes queueing later (a compact car taking a standard
    bay a standard car then waits for) is charged for it, discounted.
    gamma = 0.95 looks about 20 decisions ahead; a blocked standard bay
    costs for about 12 (mean park time 60 steps, a car every ~5 steps).
    Intervals between decisions vary; discounting is per decision, not per
    step (a simplification).

    State: car type, occupancy, queue length, free standard bays and free
    compact bays (coarse buckets), so the next state shows what a choice
    changed. Action: which compatible bay type to use (compact cars: C or
    S; other types have one), then the nearest bay of it. Nothing tells it
    that compact cars belong in compact bays: it has to learn that.
    """
    learns = True

    _OCC = [0.33, 0.67]
    _QUEUE = [5, 10]
    _FREE = [1, 3]           # free bays of a kind: 0, 1-2, 3+

    def __init__(self, seed=0, alpha=0.1, gamma=0.95, epsilon=0.3,
                 turned_away_cost=TURNED_AWAY_COST):
        super().__init__(seed)
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.meter = TrafficCost(turned_away_cost)
        self.q = {}               # state -> {bay kind: value}
        self.n = 0                # decisions made, for the epsilon decay
        self._pending = None      # (car id, state, kind) of the latest decision
        self._world = None
        self.frozen = False

    def freeze(self):
        self.frozen = True
        self.epsilon = 0.0

    def start_episode(self):
        # the run's last decision has no next one: terminal update
        if self._pending is not None and not self.frozen:
            _, s, a = self._pending
            qs = self._qs(s)
            qs[a] += self.alpha * (-self.meter.take() - qs[a])
        self._pending = None
        self.meter.reset()

    def on_step(self, world):
        self._world = world
        self.meter.on_step(world)

    @staticmethod
    def _bucket(value, thresholds):
        for i, t in enumerate(thresholds):
            if value < t:
                return i
        return len(thresholds)

    def _state(self, car, cp):
        free = {}
        for b in cp.bays.values():
            if b.is_free():
                free[b.kind] = free.get(b.kind, 0) + 1
        queue = len(self._world.gate.entry_queue) if self._world else 0
        return (car.type,
                self._bucket(cp.occupancy() / len(cp.bays), self._OCC),
                self._bucket(queue, self._QUEUE),
                self._bucket(free.get("S", 0), self._FREE),
                self._bucket(free.get("C", 0), self._FREE))

    def _qs(self, state):
        if state not in self.q:
            self.q[state] = {k: 0.0 for k in COMPATIBLE[state[0]]}
        return self.q[state]

    def choose(self, car, options, cp):
        kinds = [k for k in COMPATIBLE[car.type] if any(b.kind == k for b in options)]
        if self._pending is not None and self._pending[0] == car.id:
            # same car choosing again (its bay was taken): keep its decision
            _, s, kind = self._pending
            if kind not in kinds:
                qs = self._qs(s)
                kind = max(kinds, key=lambda k: qs[k])
                self._pending = (car.id, s, kind)
        else:
            s = self._state(car, cp)
            qs = self._qs(s)
            if self._pending is not None and not self.frozen:
                _, ps, pa = self._pending
                pq = self._qs(ps)
                target = -self.meter.take() + self.gamma * max(qs[k] for k in kinds)
                pq[pa] += self.alpha * (target - pq[pa])
            else:
                self.meter.take()
            self.n += 1
            eps = 0.0 if self.frozen else self.epsilon / (1 + self.n / 500)
            if self.rng.random() < eps:
                kind = self.rng.choice(kinds)
            else:
                kind = max(kinds, key=lambda k: qs[k])
            self._pending = (car.id, s, kind)
        return best_by([b for b in options if b.kind == kind],
                       lambda b: cp.distance(car.pos, b.pos))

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
    # 2026-12-21: representation and reward variants (see TrafficCost)
    "type_bandit":          lambda seed: TypeBandit(seed),
    "bay_bandit_shaped":    lambda seed: BayBandit(seed, compact_penalty=SHAPED_PENALTY),
    "type_bandit_shaped":   lambda seed: TypeBandit(seed, compact_penalty=SHAPED_PENALTY),
    "rule_bandit_shaped":   lambda seed: QLearning(seed, compact_penalty=SHAPED_PENALTY),
    "linear_bandit_shaped": lambda seed: LinearFA(seed, compact_penalty=SHAPED_PENALTY),
    "type_bandit_traffic":  lambda seed: TypeBandit(seed, reward="traffic"),
    "q_learn_traffic":      lambda seed: TrafficQLearning(seed),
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
