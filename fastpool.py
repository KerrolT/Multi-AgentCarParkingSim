"""Fast twin of DriverPool: the same drivers and simulation, compiled by Numba.

drivers.py, agents.py and simulation.py stay the readable reference. This
file repeats their rules on plain number arrays, which Numba turns into
machine code. Results are the same bit for bit, and test_fastpool.py checks
that. Change a rule there and it must change here too, or that test fails.

Where the speed comes from:
  cars are rows in a table, not objects, so copying the simulation for a
  replay copies a few small arrays;
  replays are skipped for cars let in during the last window steps, because
  drivers never learn from those;
  routes are looked up when the usual shortest route is clear of cars. The
  search would return that same route: it always picks the first shortest one
  in DIRS order, and blocking other cells can't put a new one ahead of it;
  pools that differ only in their reward share their random draws, which are
  the same for all of them.

Python's own random streams are kept: arrivals are drawn before the run, and
each car's stream is handed over as raw 32-bit words. Sums are added up the
way Python's sum() does it, since plain addition differs in the last digit.
"""
import random
from functools import lru_cache

import numpy as np
from numba import njit
from environment import (ALL_LAYOUTS, CAR_TYPES, CAR_WEIGHTS, COMPATIBLE,
                         PARK_TIME, CarPark)
from strategies import TURNED_AWAY_COST
from drivers import N_FEATURES, POOL_SIZE, REWARDS, SCALES, WINDOW
from simulation import WARMUP_STEPS

QUEUED, TO_BAY, PARKED, TO_EXIT, EXITING, GONE = range(6)
# columns of the per-car table
TYPE, LEFT, STATE, POS, BAY, DRIVER, SEARCH, BLOCKED, ARRIVED, ADMIT, PARKT, KIND = range(12)
# scalars
NCARS, NQ, NX, NGONE, TURNED, QSEEN, VISITORS, CHOICES, NEAREST, TOTBLOCK, OCC, QTOT, QMAX, PARKED_NOW, DRIVING, DRAWN, FREE = range(17)
N_SCALARS = FREE + 4            # FREE + kind: free bays of that kind
KINDS = "SCVD"
# who chooses the bays: drivers (learning or frozen) or a rule
LEARNING, FROZEN, NEAREST_ENTRANCE, OWN_TYPE, RANDOM = range(5)
RULES = {"nearest_entrance": NEAREST_ENTRANCE, "own_type_nearest": OWN_TYPE,
         "random": RANDOM}
WHO_WORDS, PICK_WORDS = 192, 32

# _nrt=False: no reference counting. Numba otherwise updates a counter for
# every array passed to a function, which cost more than the simulation did.
# The price is that compiled code can't create arrays, so run() is given all
# its scratch space.
compiled = njit(cache=True, _nrt=False)


@compiled
def below(words, i, n):
    """random._randbelow(n) on a stream of 32-bit words -> (value, next i)."""
    k = 0
    while (n >> k) > 0:
        k += 1
    while i < len(words):
        r = np.int64(words[i]) >> (32 - k)
        i += 1
        if r < n:
            return r, i
    raise RuntimeError("ran out of random words")


@compiled
def dot(a, b):
    """sum(x*y ...) exactly as Python 3.12+ does it (compensated)."""
    hi, lo = 0.0 + a[0] * b[0], 0.0
    for i in range(1, len(a)):
        x = a[i] * b[i]
        t = hi + x
        if abs(hi) >= abs(x):
            lo += (hi - t) + x
        else:
            lo += (x - t) + hi
        hi = t
    return hi + lo if lo != 0.0 and np.isfinite(lo) else hi


@compiled
def first_step(start, goal, usual, at, nbr, row, bit, open_, flood):
    """First cell of the route find_path would pick, or -1 if there is none.

    usual[cell]: next cell towards goal when no car is in the way. open_ has
    one number per row of the map, with a bit set for each road cell that is
    free of cars, so a whole row is searched at once.

    The search spreads out from the goal until it reaches start. The first
    neighbour of start (in DIRS order) that was one step nearer is where
    find_path would go too: it picks the first shortest route in that order.
    """
    if start == goal or usual[start] < 0:
        return -1
    cur = usual[start]
    while cur != goal and at[cur] < 0:
        cur = usual[cur]
    if cur == goal:
        return usual[start]

    now, new, left = flood[0], flood[1], flood[2]   # left: cells not reached
    rows = len(open_)
    for k in range(rows):
        now[k] = 0
        left[k] = open_[k]
    sr, sb = row[start], bit[start]
    left[sr] |= sb
    now[row[goal]] = bit[goal]
    left[row[goal]] &= ~bit[goal]
    while True:
        some = 0
        for k in range(rows):
            x = (now[k] << 1) | (now[k] >> 1)
            if k > 0:
                x |= now[k - 1]
            if k < rows - 1:
                x |= now[k + 1]
            x &= left[k]
            new[k] = x
            some |= x
        if some == 0:
            return -1
        if new[sr] & sb:
            for k in range(4):
                c = nbr[start, k]
                if c >= 0 and now[row[c]] & bit[c]:
                    return c
        for k in range(rows):
            left[k] &= ~new[k]
        now, new = new, now


@compiled
def who_drives(ty, words, here, by_type, n, perm):
    """DriverPool.driver_of: the first driver of a shuffled list who isn't
    here, or -1. Shuffles only as far as needed."""
    q, i = below(words, 0, n)
    if not here[by_type[ty, q]]:
        return by_type[ty, q]
    for j in range(n):
        perm[j] = by_type[ty, j]
    i = 0
    for j in range(n):
        q, i = below(words, i, n - j)
        d = perm[q]
        perm[q] = perm[n - j - 1]
        if not here[d]:
            return d
    return -1


@compiled
def choose(c, st, m, r, L, mode, scales, tmp, out_x, record):
    C, cars, queue, exitq, gone, at, occ, res, here, open_, s = st
    road, nbr, bay_cell, bay_kind, dist, entrance, exit_, compat, reach, usual, row, bit = m
    who, pick, by_type, ntype = r
    W, visits_n = L
    xs, opts, ties = tmp[0], tmp[1], tmp[2]
    ty = C[c, TYPE]
    nopt = 0
    for b in range(len(bay_cell)):
        if occ[b] < 0 and res[b] < 0 and compat[ty, bay_kind[b]]:
            opts[nopt] = b
            nopt += 1
    if nopt == 0:
        raise RuntimeError("no options")
    away = dist[C[c, POS]]

    if mode == RANDOM:                      # one stream for the whole run
        q, s[DRAWN] = below(pick[0], s[DRAWN], nopt)
        return opts[q]
    if mode == NEAREST_ENTRANCE or mode == OWN_TYPE:
        best = -1
        own = mode == OWN_TYPE and s[FREE + ty] > 0     # types and kinds match
        for o in range(nopt):
            b = opts[o]
            if (not own or bay_kind[b] == ty) and (
                    best < 0 or away[b] < away[best]):
                best = b
        return best

    d = (who_drives(ty, who[c], here, by_type, ntype[ty], tmp[4])
         if ntype[ty] else -1)
    C[c, DRIVER] = d
    if d < 0:
        s[VISITORS] += 1
        q, _ = below(pick[c], 0, nopt)
        return opts[q]
    here[d] = 1
    a0 = s[QSEEN] / scales[0]
    a1, a2 = s[FREE] / scales[1], s[FREE + 1] / scales[1]
    for o in range(nopt):
        b = opts[o]
        cc = 1.0 if bay_kind[b] == 1 else 0.0
        x = xs[o]
        x[0] = 1.0
        x[1] = away[b] / reach
        x[2] = cc
        x[3], x[4], x[5] = a0, a1, a2
        x[6], x[7], x[8] = cc * a0, cc * a1, cc * a2
    i = 0
    got = -1
    if mode == LEARNING:
        # random.random() from two words
        u = ((np.int64(pick[c, 0]) >> 5) * 67108864.0
             + (np.int64(pick[c, 1]) >> 6)) * (1.0 / 9007199254740992.0)
        i = 2
        if u < 0.3 / (1 + visits_n[d] / 50):
            got, i = below(pick[c], i, nopt)
    if got < 0:
        best = -np.inf
        nt = 0
        for o in range(nopt):
            v = dot(W[d], xs[o])
            if v > best:
                best, nt = v, 0
            if v == best:
                ties[nt] = o
                nt += 1
        q, i = below(pick[c], i, nt)
        got = ties[q]
    if record:
        for f in range(9):
            out_x[c, f] = xs[got, f]
        lo = hi = xs[0, 1]
        for o in range(nopt):
            lo = min(lo, xs[o, 1])
            hi = max(hi, xs[o, 1])
        if hi > lo:
            s[CHOICES] += 1
            s[NEAREST] += xs[got, 1] == lo
    return opts[got]


@compiled
def arrive(t, st, plan, max_queue):
    C, cars, queue, exitq, gone, at, occ, res, here, open_, s = st
    arr, types, stay = plan
    c = arr[t]
    if c < 0:
        return
    if s[NQ] >= max_queue:
        s[TURNED] += 1
        return
    C[c, TYPE], C[c, LEFT] = types[c], stay[c]
    C[c, STATE] = QUEUED
    C[c, BAY] = C[c, DRIVER] = -1
    C[c, SEARCH] = C[c, BLOCKED] = 0
    C[c, ARRIVED] = t
    cars[s[NCARS]] = c
    s[NCARS] += 1
    queue[s[NQ]] = c
    s[NQ] += 1


@compiled
def observe(st):
    """DriverPool.on_step: returns the step's traffic."""
    C, cars, queue, exitq, gone, at, occ, res, here, open_, s = st
    s[QSEEN] = s[NQ]
    for i in range(s[NGONE]):
        d = C[gone[i], DRIVER]
        if d >= 0:
            here[d] = 0
    s[NGONE] = 0
    return s[NQ] + s[DRIVING]


@compiled
def candidate(st, m):
    C, cars, queue, exitq, gone, at, occ, res, here, open_, s = st
    entrance, compat = m[5], m[7]
    if at[entrance] >= 0:
        return -1
    for i in range(s[NQ]):
        ty = C[queue[i], TYPE]
        for k in range(4):
            if s[FREE + k] > 0 and compat[ty, k]:
                return queue[i]
    return -1


@compiled
def drop(a, n, v):
    j = 0
    for i in range(n):
        if a[i] != v:
            a[j] = a[i]
            j += 1
    return j


@compiled
def act(t, cand, st, m, r, L, mode, scales, tmp, out_x, record):
    """Gate, then every car."""
    C, cars, queue, exitq, gone, at, occ, res, here, open_, s = st
    road, nbr, bay_cell, bay_kind, dist, entrance, exit_, compat, reach, usual, row, bit = m
    release = s[NX] > 0
    if cand >= 0:
        s[NQ] = drop(queue, s[NQ], cand)
        C[cand, POS] = entrance
        at[entrance] = cand
        open_[row[entrance]] &= ~bit[entrance]
        C[cand, STATE] = TO_BAY
        C[cand, ADMIT] = t
        s[DRIVING] += 1
    if release:
        c = exitq[0]
        s[NX] -= 1
        for i in range(s[NX]):
            exitq[i] = exitq[i + 1]
        p = C[c, POS]
        at[p] = -1
        open_[row[p]] |= bit[p]
        C[c, STATE] = GONE
        gone[s[NGONE]] = c
        s[NGONE] += 1
    alive = 0
    for i in range(s[NCARS]):
        c = cars[i]
        car = C[c]
        state = car[STATE]
        if state == GONE:
            s[TOTBLOCK] += car[BLOCKED] + 1     # a leaving car counts one more
            continue
        cars[alive] = c
        alive += 1
        if state == PARKED:
            if car[LEFT] <= 0:
                car[STATE] = TO_EXIT
            else:
                car[LEFT] -= 1
            continue
        if state == QUEUED or state == EXITING:
            continue
        pos = car[POS]
        if state == TO_BAY:
            car[SEARCH] += 1
            if car[BAY] < 0:
                b = choose(c, st, m, r, L, mode, scales, tmp, out_x, record)
                res[b] = c
                car[BAY] = b
                s[FREE + bay_kind[b]] -= 1
            goal, way = bay_cell[car[BAY]], usual[car[BAY]]
        else:
            goal, way = exit_, usual[len(bay_cell)]
        nxt = first_step(pos, goal, way, at, nbr, row, bit, open_, tmp[3])
        if nxt < 0 or at[nxt] >= 0:
            car[BLOCKED] += 1
            continue
        if at[pos] == c:
            at[pos] = -1
            open_[row[pos]] |= bit[pos]
        if state == TO_EXIT and car[BAY] >= 0:
            b = car[BAY]
            occ[b] = -1
            car[BAY] = -1
            s[FREE + bay_kind[b]] += 1
            s[PARKED_NOW] -= 1
        car[POS] = nxt
        if road[nxt]:
            at[nxt] = c
            open_[row[nxt]] &= ~bit[nxt]
        if nxt == goal:
            if state == TO_BAY:
                b = car[BAY]
                res[b] = -1
                occ[b] = c
                car[STATE] = PARKED
                car[PARKT] = t
                car[KIND] = bay_kind[b]
                s[PARKED_NOW] += 1
                s[DRIVING] -= 1
            else:
                car[STATE] = EXITING
                exitq[s[NX]] = c
                s[NX] += 1
    s[NCARS] = alive


@compiled
def copy_array(a, b):
    for i in range(len(a)):
        b[i] = a[i]


@compiled
def copy_state(a, b):
    """Copies a run into b's arrays. Only cars that are here need copying:
    arrive() fills in the row of any car that comes later."""
    s = a[10]
    for i in range(s[NCARS]):               # includes any car just gone
        c = a[1][i]
        b[1][i] = c
        for f in range(BLOCKED + 1):        # later columns are only logs
            b[0][c, f] = a[0][c, f]
    for i in range(s[NQ]):
        b[2][i] = a[2][i]
    for i in range(s[NX]):
        b[3][i] = a[3][i]
    for i in range(s[NGONE]):
        b[4][i] = a[4][i]
    copy_array(a[5], b[5])
    copy_array(a[6], b[6])
    copy_array(a[7], b[7])
    copy_array(a[8], b[8])
    copy_array(a[9], b[9])
    copy_array(s, b[10])


@compiled
def run(steps, st, alt, m, r, L, P, plan, max_queue, mode, reward, window,
        scales, tmp, logs):
    C, cars, queue, exitq, gone, at, occ, res, here, open_, s = st
    W, visits_n = L
    out_x, traffic, turned, without, order, px = logs
    nv = 0
    for t in range(steps):
        arrive(t, st, plan, max_queue)
        traffic[t] = observe(st)
        turned[t] = s[TURNED]
        cand = candidate(st, m)
        # visits too late to see the full window are never learned from
        if cand >= 0 and mode == LEARNING and t + window < steps:
            order[nv] = cand
            nv += 1
            if reward == 2:
                copy_state(st, alt)
                a = alt[10]
                a[NCARS] = drop(alt[1], a[NCARS], cand)
                a[NQ] = drop(alt[2], a[NQ], cand)
                cost = 0
                observe(alt)        # the queue is one car shorter now
                act(t, candidate(alt, m), alt, m, r, L, mode, scales, tmp,
                            out_x, False)
                for u in range(t + 1, t + window):
                    arrive(u, alt, plan, max_queue)
                    cost += observe(alt)
                    act(u, candidate(alt, m), alt, m, r, L, mode, scales, tmp,
                                out_x, False)
                arrive(t + window, alt, plan, max_queue)
                cost += observe(alt)
                without[cand] = cost + TURNED_AWAY_COST * (a[TURNED] - turned[t])
        act(t, cand, st, m, r, L, mode, scales, tmp, out_x, True)
        s[OCC] += s[PARKED_NOW]
        s[QTOT] += s[NQ]
        s[QMAX] = max(s[QMAX], s[NQ])

    for v in range(nv):
        c = order[v]
        d = C[c, DRIVER]
        t = C[c, ADMIT]
        if d < 0:
            continue
        if reward == 0:
            rew = -C[c, SEARCH]
        else:
            cost = TURNED_AWAY_COST * (turned[t + window] - turned[t])
            for u in range(t + 1, t + window + 1):
                cost += traffic[u]
            rew = -(cost - without[c]) if reward == 2 else -cost
        x = out_x[c]
        for i in range(9):
            px[i] = dot(P[d, i], x)
        gain = 1 / (1 + dot(x, px))
        error = rew - dot(W[d], x)
        for i in range(9):
            k = gain * px[i]
            W[d, i] += k * error
            for j in range(9):
                P[d, i, j] -= k * px[j]
        visits_n[d] += 1


def _mean(v):
    """statistics.mean for ints: exact, and an int when it is whole."""
    n = len(v)
    if not n:
        return 0
    s = int(v.sum())
    return s // n if s % n == 0 else s / n


@lru_cache(maxsize=None)
def _map(layout):
    """Everything about a layout that never changes, as arrays."""
    cp = CarPark(ALL_LAYOUTS[layout])
    n = cp.rows * cp.cols
    if cp.cols > 62:
        raise ValueError("first_step() packs a row into one 64-bit number")

    def cell(pos):
        return pos[0] * cp.cols + pos[1]

    road, nbr = np.zeros(n, np.bool_), np.full((n, 4), -1)
    for p in cp.road:
        road[cell(p)] = True
    for p, qs in cp.neighbours.items():
        nbr[cell(p), :len(qs)] = [cell(q) for q in qs]
    bays = list(cp.bays.values())
    goals = [b.pos for b in bays] + [cp.exit]
    dist = np.zeros((n, len(bays)), np.int64)     # cars only choose at the
    for j, b in enumerate(bays):                  # entrance
        dist[cell(cp.entrance), j] = cp.distance(cp.entrance, b.pos)
    usual = np.full((len(goals), n), -1)
    for g, goal in enumerate(goals):
        for p in [*cp.road, *cp.bays]:
            path = cp.find_path(p, goal, frozenset())
            if path:
                usual[g, cell(p)] = cell(path[0])
    compat = np.array([[k in COMPATIBLE[t] for k in KINDS] for t in CAR_TYPES])
    return (road, nbr, np.array([cell(p) for p in goals[:-1]]),
            np.array([KINDS.index(b.kind) for b in bays]), dist,
            cell(cp.entrance), cell(cp.exit), compat, cp.rows + cp.cols, usual,
            np.arange(n) // cp.cols, 1 << (np.arange(n) % cp.cols))


@lru_cache(maxsize=4)
def _arrivals(seed, steps, rate, park_time):
    """Every arrival of a run: (car id or -1 per step, types, park times)."""
    rng = random.Random(seed)
    arr = np.full(steps, -1)
    types, stay = [], []
    for t in range(steps):
        if rng.random() < rate:
            arr[t] = len(types)
            types.append(CAR_TYPES.index(
                rng.choices(CAR_TYPES, weights=CAR_WEIGHTS)[0]))
            stay.append(rng.randint(*park_time))
    return arr, np.array(types, np.int64), np.array(stay, np.int64)


def _words(rng, n):
    """The next n 32-bit words of a random stream."""
    return rng.getrandbits(32 * n).to_bytes(4 * n, "little")


@lru_cache(maxsize=4)
def _draws(pool_seed, episode, n):
    """What random.Random(f"{seed}/{episode}/{car}/{what}") gives each car."""
    who, pick = bytearray(), bytearray()
    rng, start = random.Random(0), f"{pool_seed}/{episode}/"
    for c in range(n):
        rng.seed(f"{start}{c}/who")
        who += _words(rng, WHO_WORDS)
        rng.seed(f"{start}{c}/pick")
        pick += _words(rng, PICK_WORDS)
    return (np.frombuffer(who, np.uint32).reshape(n, WHO_WORDS),
            np.frombuffer(pick, np.uint32).reshape(n, PICK_WORDS))


def _state(n, m, n_drivers):
    kinds, row, bit = m[3], m[10], m[11]

    def empty(k):
        return np.full(k, -1, np.int32)
    s = np.zeros(N_SCALARS, np.int64)
    for k in range(4):
        s[FREE + k] = (kinds == k).sum()
    open_ = np.zeros(row.max() + 1, np.int64)
    np.bitwise_or.at(open_, row[m[0]], bit[m[0]])
    return (np.full((n, 12), -1, np.int32), empty(n + 1), empty(n + 1),
            empty(n + 1), empty(n + 1), empty(len(row)), empty(len(kinds)),
            empty(len(kinds)), np.zeros(n_drivers, np.int8), open_, s)


def _scratch(n, m, steps, n_drivers):
    """Working space for run(): (tmp, logs)."""
    nbays, rows = len(m[3]), m[10].max() + 1

    def ints(k):
        return np.zeros(k, np.int64)
    # features, options, ties, route search, shuffled drivers
    tmp = (np.zeros((nbays, 9)), ints(nbays), ints(nbays),
           np.zeros((3, rows), np.int64), ints(n_drivers))
    # per car: features of its choice; per step: traffic, turned away;
    # per car: cost without it, order let in; and one for learning
    return tmp, (np.zeros((n, 9)), ints(steps), ints(steps), ints(n), ints(n),
                 np.zeros(9))


NOBODY = (np.zeros((1, 9)), np.zeros(1, np.int64)), np.zeros((1, 9, 9))


def run_rule(name, seed, layout="baseline", steps=500, arrival_rate=0.3,
             max_queue=15, late_from=WARMUP_STEPS, park_time=PARK_TIME):
    """run_simulation(STRATEGIES[name], seed, ...) for a rule in RULES."""
    m = _map(layout)
    plan = _arrivals(seed, steps, arrival_rate, park_time)
    n = len(plan[1])
    words = np.zeros((1, 1), np.uint32)
    if name == "random":                    # its own stream, one draw per car
        words = np.frombuffer(_words(random.Random(seed + 10_000), 40 * n + 40),
                              np.uint32).reshape(1, -1)
    st = _state(n, m, 1)
    run(steps, st, st, m, (words, words, np.zeros((4, 1), np.int64),
                           np.zeros(4, np.int64)),
        *NOBODY, plan, max_queue, RULES[name], 0, WINDOW, SCALES,
        *_scratch(n, m, steps, 1))
    return _result(st, plan, m, steps, late_from)


def _result(st, plan, m, steps, late_from):
    """Simulation.result()"""
    C, s, arr, types = st[0].T.astype(np.int64), st[10], plan[0], plan[1]
    arrivals, turned = len(types), int(s[TURNED])
    wait = C[ADMIT] - C[ARRIVED]
    admitted, parked = C[ADMIT] >= 0, C[PARKT] >= 0
    late_parked = C[PARKT] >= late_from
    late = arr[late_from:]
    late = late[late >= 0]
    turned_late = int((C[ARRIVED][late] < 0).sum())
    out = {
        "arrivals": arrivals,
        "admitted": int(admitted.sum()),
        "turned_away": turned,
        "turned_away_pct": 100 * turned / arrivals if arrivals else 0,
        "queue_wait": _mean(wait[admitted]),
        "drive_to_bay": (int(C[SEARCH][parked].sum()) / int(parked.sum())
                         if parked.any() else 0),
        "blocked_steps": int(s[TOTBLOCK]),
        "occupancy": int(s[OCC]) / (steps * len(m[2])),
        "mean_queue_len": int(s[QTOT]) / steps,
        "max_queue_len": int(s[QMAX]),
    }
    for i, t in enumerate(CAR_TYPES):
        out[f"wait_{t}"] = _mean(wait[admitted & (types == i)])
    out["queue_wait_late"] = _mean(wait[C[ADMIT] >= late_from])
    out["drive_to_bay_late"] = _mean(C[SEARCH][late_parked])
    out["turned_away_late"] = turned_late
    out["turned_away_pct_late"] = (100 * turned_late / len(late)
                                   if len(late) else 0)
    for key, some in (("compact_in_s", parked), ("compact_in_s_late", late_parked)):
        kinds = C[KIND][some & (types == 1)]
        out[key] = 100 * int((kinds == 0).sum()) / len(kinds) if len(kinds) else 0
    return out


class FastPool:
    """Use like a DriverPool, but it plays its own runs: pool.run(seed) gives
    what run_simulation(None, seed, strategy=pool) would. One pool, one layout."""

    def __init__(self, seed=0, reward="selfish", size=POOL_SIZE,
                 layout="baseline", window=WINDOW, scales=SCALES):
        self.seed, self.reward = seed, REWARDS.index(reward)
        self.map = _map(layout)
        self.window, self.scales = window, scales
        total = sum(CAR_WEIGHTS)
        self.ntype = np.array([round(size * w / total) for w in CAR_WEIGHTS])
        n = int(self.ntype.sum())
        self.by_type = np.zeros((4, self.ntype.max()), np.int64)
        for i, k in enumerate(self.ntype):
            start = self.ntype[:i].sum()
            self.by_type[i, :k] = np.arange(start, start + k)
        self.W = np.zeros((n, N_FEATURES))
        self.P = np.zeros((n, N_FEATURES, N_FEATURES))
        for i in range(N_FEATURES):
            self.P[:, i, i] = 1 / 0.1
        self.visits = np.zeros(n, np.int64)
        self.frozen, self.episode = False, 0
        self.visitors = self.choices = self.nearest = 0

    def freeze(self):
        """Stop exploring and learning. (Drivers already learned from the last
        run when it ended.)"""
        self.frozen = True

    def run(self, seed, steps=500, arrival_rate=0.3, max_queue=15,
            late_from=WARMUP_STEPS, park_time=PARK_TIME):
        self.episode += 1
        plan = _arrivals(seed, steps, arrival_rate, park_time)
        n = len(plan[1])
        st = _state(n, self.map, len(self.visits))
        alt = _state(n, self.map, len(self.visits))
        run(steps, st, alt, self.map,
            (*_draws(self.seed, self.episode, n), self.by_type, self.ntype),
            (self.W, self.visits), self.P, plan, max_queue,
            FROZEN if self.frozen else LEARNING, self.reward,
            self.window, self.scales,
            *_scratch(n, self.map, steps, len(self.visits)))
        s = st[10]
        self.visitors += int(s[VISITORS])
        self.choices += int(s[CHOICES])
        self.nearest += int(s[NEAREST])
        return _result(st, plan, self.map, steps, late_from)
