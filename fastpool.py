"""Fast twin of DriverPool: the same drivers and simulation, compiled by Numba.

drivers.py, agents.py and simulation.py stay the readable reference. This
file repeats their rules on plain number arrays, which Numba turns into
machine code. Results are the same bit for bit, and test_fastpool.py checks
that. Change a rule there and it must change here too, or that test fails.

Where the speed comes from:
  cars are rows in a table, not objects, so copying the simulation for a
  replay copies a few small arrays;
  replays are skipped for cars let in during the last WINDOW steps, because
  drivers never learn from those.

Python's own random streams are kept: arrivals are drawn before the run, and
each car's stream is handed over as raw 32-bit words. Sums are added up the
way Python's sum() does it, since plain addition differs in the last digit.
"""
import random
import numpy as np
from numba import njit
from environment import CarPark, LAYOUTS, CAR_TYPES, CAR_WEIGHTS, COMPATIBLE
from strategies import TURNED_AWAY_COST
from drivers import N_FEATURES, POOL_SIZE, REWARDS, WINDOW
from simulation import WARMUP_STEPS

QUEUED, TO_BAY, PARKED, TO_EXIT, EXITING, GONE = range(6)
# rows of the per-car table
TYPE, LEFT, STATE, POS, BAY, DRIVER, SEARCH, BLOCKED, ARRIVED, ADMIT, PARKT, KIND = range(12)
# scalars
NCARS, NQ, NX, NGONE, TURNED, QSEEN, VISITORS, CHOICES, NEAREST, TOTBLOCK, OCC, QTOT, QMAX = range(13)
KINDS = "SCVD"
WHO_WORDS, PICK_WORDS = 192, 32


@njit(cache=True)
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


@njit(cache=True)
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


@njit(cache=True)
def first_step(start, goal, at, road, nbr, seen, first, fifo, stamp):
    """First cell of the BFS route, or -1. Same tie-breaks as find_path."""
    if start == goal:
        return -1
    seen[start] = stamp
    fifo[0] = start
    head, tail = 0, 1
    while head < tail:
        cur = fifo[head]
        head += 1
        for k in range(4):
            nxt = nbr[cur, k]
            if nxt < 0 or seen[nxt] == stamp:
                continue
            f = nxt if cur == start else first[cur]
            if nxt == goal:
                return f
            if not road[nxt] or at[nxt] >= 0:
                continue
            seen[nxt] = stamp
            first[nxt] = f
            fifo[tail] = nxt
            tail += 1
    return -1


@njit(cache=True)
def choose(c, st, m, r, L, frozen, xs, out_x, record):
    C, cars, queue, exitq, gone, at, occ, res, here, s = st
    road, nbr, bay_cell, bay_kind, dist, entrance, exit_, compat, reach = m
    who, pick, by_type, ntype = r
    W, visits_n = L
    ty = C[TYPE, c]
    # who drives it
    n = ntype[ty]
    perm = by_type[ty].copy()
    i, d = 0, -1
    for j in range(n):
        q, i = below(who[c], i, n - j)
        cand = perm[q]
        perm[q] = perm[n - j - 1]
        if not here[cand]:
            d = cand
            break
    C[DRIVER, c] = d
    if d < 0:
        s[VISITORS] += 1
    else:
        here[d] = 1
    # options and features
    nopt = 0
    fs = fc = 0
    opts = np.empty(len(bay_cell), np.int64)
    for b in range(len(bay_cell)):
        if occ[b] < 0 and res[b] < 0:
            k = bay_kind[b]
            fs += k == 0
            fc += k == 1
            if compat[ty, k]:
                opts[nopt] = b
                nopt += 1
    if nopt == 0:
        raise RuntimeError("no options")
    if d < 0:
        q, _ = below(pick[c], 0, nopt)
        return opts[q]
    a0, a1, a2 = s[QSEEN] / 15, fs / 10, fc / 10
    for o in range(nopt):
        b = opts[o]
        cc = 1.0 if bay_kind[b] == 1 else 0.0
        x = xs[o]
        x[0] = 1.0
        x[1] = dist[C[POS, c], b] / reach
        x[2] = cc
        x[3], x[4], x[5] = a0, a1, a2
        x[6], x[7], x[8] = cc * a0, cc * a1, cc * a2
    i = 0
    got = -1
    if not frozen:
        u = ((np.int64(pick[c, 0]) >> 5) * 67108864.0 + (np.int64(pick[c, 1]) >> 6)) * (1.0 / 9007199254740992.0)
        i = 2
        if u < 0.3 / (1 + visits_n[d] / 50):
            got, i = below(pick[c], i, nopt)
    if got < 0:
        best = -np.inf
        ties = np.empty(nopt, np.int64)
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
        out_x[c] = xs[got]
        lo = hi = xs[0, 1]
        for o in range(nopt):
            lo = min(lo, xs[o, 1])
            hi = max(hi, xs[o, 1])
        if hi > lo:
            s[CHOICES] += 1
            s[NEAREST] += xs[got, 1] == lo
    return opts[got]


@njit(cache=True)
def arrive(t, st, arr, max_queue):
    C, cars, queue, exitq, gone, at, occ, res, here, s = st
    c = arr[t]
    if c >= 0:
        if s[NQ] >= max_queue:
            s[TURNED] += 1
        else:
            C[STATE, c] = QUEUED
            C[ARRIVED, c] = t
            cars[s[NCARS]] = c
            s[NCARS] += 1
            queue[s[NQ]] = c
            s[NQ] += 1


@njit(cache=True)
def observe(st):
    """DriverPool.on_step: returns the step's traffic."""
    C, cars, queue, exitq, gone, at, occ, res, here, s = st
    s[QSEEN] = s[NQ]
    for i in range(s[NGONE]):
        d = C[DRIVER, gone[i]]
        if d >= 0:
            here[d] = 0
    s[NGONE] = 0
    n = s[NQ]
    for i in range(s[NCARS]):
        n += C[STATE, cars[i]] == TO_BAY
    return n


@njit(cache=True)
def candidate(st, m):
    C, cars, queue, exitq, gone, at, occ, res, here, s = st
    road, nbr, bay_cell, bay_kind, dist, entrance, exit_, compat, reach = m
    if at[entrance] >= 0 or s[NQ] == 0:
        return -1
    free = np.zeros(4, np.bool_)
    for b in range(len(bay_cell)):
        if occ[b] < 0 and res[b] < 0:
            free[bay_kind[b]] = True
    for i in range(s[NQ]):
        ty = C[TYPE, queue[i]]
        for k in range(4):
            if free[k] and compat[ty, k]:
                return queue[i]
    return -1


@njit(cache=True)
def drop(a, n, v):
    j = 0
    for i in range(n):
        if a[i] != v:
            a[j] = a[i]
            j += 1
    return j


@njit(cache=True)
def act(t, cand, st, m, r, L, frozen, xs, out_x, record, seen, first, fifo, stamp):
    """Gate, then every car."""
    C, cars, queue, exitq, gone, at, occ, res, here, s = st
    road, nbr, bay_cell, bay_kind, dist, entrance, exit_, compat, reach = m
    release = s[NX] > 0
    if cand >= 0:
        s[NQ] = drop(queue, s[NQ], cand)
        C[POS, cand] = entrance
        at[entrance] = cand
        C[STATE, cand] = TO_BAY
        C[ADMIT, cand] = t
    if release:
        c = exitq[0]
        s[NX] -= 1
        for i in range(s[NX]):
            exitq[i] = exitq[i + 1]
        at[C[POS, c]] = -1
        C[STATE, c] = GONE
        gone[s[NGONE]] = c
        s[NGONE] += 1
    alive = 0
    for i in range(s[NCARS]):
        c = cars[i]
        state = C[STATE, c]
        if state == GONE:
            s[TOTBLOCK] += C[BLOCKED, c] + 1     # a leaving car counts one more
            continue
        cars[alive] = c
        alive += 1
        if state == QUEUED or state == EXITING:
            continue
        if state == PARKED:
            if C[LEFT, c] <= 0:
                C[STATE, c] = TO_EXIT
            else:
                C[LEFT, c] -= 1
            continue
        pos = C[POS, c]
        if state == TO_BAY:
            C[SEARCH, c] += 1
            if C[BAY, c] < 0:
                b = choose(c, st, m, r, L, frozen, xs, out_x, record)
                res[b] = c
                C[BAY, c] = b
            goal = bay_cell[C[BAY, c]]
        else:
            goal = exit_
        stamp += 1
        nxt = first_step(pos, goal, at, road, nbr, seen, first, fifo, stamp)
        if nxt < 0 or at[nxt] >= 0:
            C[BLOCKED, c] += 1
            continue
        if at[pos] == c:
            at[pos] = -1
        if state == TO_EXIT and C[BAY, c] >= 0:
            occ[C[BAY, c]] = -1
            C[BAY, c] = -1
        C[POS, c] = nxt
        if road[nxt]:
            at[nxt] = c
        if nxt == goal:
            if state == TO_BAY:
                b = C[BAY, c]
                res[b] = -1
                occ[b] = c
                C[STATE, c] = PARKED
                C[PARKT, c] = t
                C[KIND, c] = bay_kind[b]
            else:
                C[STATE, c] = EXITING
                exitq[s[NX]] = c
                s[NX] += 1
    s[NCARS] = alive
    return stamp


@njit(cache=True)
def copy_state(a, b, ncars_ever):
    for f in range(9):                      # later rows are never read back
        for c in range(ncars_ever):
            b[0][f, c] = a[0][f, c]
    s = a[9]
    b[1][:s[NCARS]] = a[1][:s[NCARS]]
    b[2][:s[NQ]] = a[2][:s[NQ]]
    b[3][:s[NX]] = a[3][:s[NX]]
    b[4][:s[NGONE]] = a[4][:s[NGONE]]
    b[5][:] = a[5]
    b[6][:] = a[6]
    b[7][:] = a[7]
    b[8][:] = a[8]
    b[9][:] = s


@njit(cache=True)
def run(steps, st, alt, m, r, L, P, arr, max_queue, frozen, reward):
    C, cars, queue, exitq, gone, at, occ, res, here, s = st
    n = C.shape[1]
    W, visits_n = L
    xs = np.zeros((len(m[2]), 9))
    out_x = np.zeros((n, 9))
    dummy = np.zeros((1, 9))
    ncell = len(at)
    seen = np.zeros(ncell, np.int64)
    first = np.zeros(ncell, np.int64)
    fifo = np.zeros(ncell, np.int64)
    traffic = np.zeros(steps, np.int64)
    turned = np.zeros(steps, np.int64)
    without = np.zeros(n, np.int64)
    order = np.empty(n, np.int64)
    nv = 0
    stamp = 0
    for t in range(steps):
        arrive(t, st, arr, max_queue)
        traffic[t] = observe(st)
        turned[t] = s[TURNED]
        cand = candidate(st, m)
        if cand >= 0 and not frozen:
            order[nv] = cand
            nv += 1
            if reward == 2 and t + WINDOW < steps:      # else never learned from
                copy_state(st, alt, n)
                a = alt[9]
                a[NCARS] = drop(alt[1], a[NCARS], cand)
                a[NQ] = drop(alt[2], a[NQ], cand)
                cost = 0
                for u in range(t, t + WINDOW + 1):
                    if u > t:
                        arrive(u, alt, arr, max_queue)
                    now = observe(alt)
                    if u > t:
                        cost += now
                    if u < t + WINDOW:
                        stamp = act(u, candidate(alt, m), alt, m, r, L, False, xs,
                                    dummy, False, seen, first, fifo, stamp)
                without[cand] = cost + TURNED_AWAY_COST * (a[TURNED] - turned[t])
        stamp = act(t, cand, st, m, r, L, frozen, xs, out_x, True, seen, first, fifo, stamp)
        for b in range(len(occ)):
            s[OCC] += occ[b] >= 0
        s[QTOT] += s[NQ]
        s[QMAX] = max(s[QMAX], s[NQ])
    if frozen:
        return
    px = np.empty(9)
    for v in range(nv):
        c = order[v]
        d = C[DRIVER, c]
        t = C[ADMIT, c]
        if d < 0 or t + WINDOW >= steps:
            continue
        if reward == 0:
            rew = -C[SEARCH, c]
        else:
            cost = TURNED_AWAY_COST * (turned[t + WINDOW] - turned[t])
            for u in range(t + 1, t + WINDOW + 1):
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


class FastPool:
    """Use like a DriverPool, but it plays its own runs: pool.run(seed) gives
    what run_simulation(None, seed, strategy=pool) would. One pool, one layout."""

    def __init__(self, seed=0, reward="selfish", size=POOL_SIZE, layout="baseline"):
        self.seed, self.reward = seed, REWARDS.index(reward)
        total = sum(CAR_WEIGHTS)
        counts = [round(size * w / total) for w in CAR_WEIGHTS]
        n = sum(counts)
        self.ntype = np.array(counts)
        self.by_type = np.zeros((4, max(counts)), np.int64)
        k = 0
        for i, c in enumerate(counts):
            self.by_type[i, :c] = range(k, k + c)
            k += c
        self.W = np.zeros((n, N_FEATURES))
        self.P = np.zeros((n, N_FEATURES, N_FEATURES))
        for i in range(N_FEATURES):
            self.P[:, i, i] = 1 / 0.1
        self.visits = np.zeros(n, np.int64)
        self.frozen, self.episode = False, 0
        self.visitors = self.choices = self.nearest = 0
        cp = CarPark(LAYOUTS[layout])
        cell = lambda p: p[0] * cp.cols + p[1]
        N = cp.rows * cp.cols
        road, nbr = np.zeros(N, np.bool_), np.full((N, 4), -1)
        for p in cp.road:
            road[cell(p)] = True
        for p, qs in cp.neighbours.items():
            nbr[cell(p), :len(qs)] = [cell(q) for q in qs]
        bays = list(cp.bays.values())
        dist = np.zeros((N, len(bays)), np.int64)
        for j, b in enumerate(bays):
            dist[cell(cp.entrance), j] = cp.distance(cp.entrance, b.pos)
        compat = np.array([[k in COMPATIBLE[t] for k in KINDS] for t in CAR_TYPES])
        self.m = (road, nbr, np.array([cell(b.pos) for b in bays]),
                  np.array([KINDS.index(b.kind) for b in bays]), dist,
                  cell(cp.entrance), cell(cp.exit), compat, cp.rows + cp.cols)

    def freeze(self):
        """Stop exploring and learning. (Drivers already learned from the last
        run when it ended.)"""
        self.frozen = True

    def _state(self, n, stay, types):
        N, B = len(self.m[0]), len(self.m[2])
        C = np.full((12, n), -1, np.int64)
        C[TYPE], C[LEFT] = types, stay
        C[SEARCH] = C[BLOCKED] = 0
        e = lambda k: np.full(k, -1, np.int64)
        return (C, e(n + 1), e(n + 1), e(n + 1), e(n + 1), e(N), e(B), e(B),
                np.zeros(len(self.visits), np.int64), np.zeros(13, np.int64))

    def run(self, seed, steps=500, arrival_rate=0.3, max_queue=15,
            late_from=WARMUP_STEPS):
        self.episode += 1
        rng = random.Random(seed)
        horizon = steps + WINDOW + 1
        arr = np.full(horizon, -1)
        types, stay = [], []
        idx = {t: i for i, t in enumerate(CAR_TYPES)}
        in_run = 0
        for t in range(horizon):
            if rng.random() < arrival_rate:
                arr[t] = len(types)
                types.append(idx[rng.choices(CAR_TYPES, weights=CAR_WEIGHTS)[0]])
                stay.append(rng.randint(20, 100))
            if t == steps - 1:
                in_run = len(types)
        n = len(types)
        # random.Random(f"{seed}/{episode}/{car}/{what}") as raw 32-bit words
        who, pick = bytearray(), bytearray()
        g, pre = random.Random(0), f"{self.seed}/{self.episode}/"
        for c in range(n):
            g.seed(f"{pre}{c}/who")
            who += g.getrandbits(32 * WHO_WORDS).to_bytes(4 * WHO_WORDS, "little")
            g.seed(f"{pre}{c}/pick")
            pick += g.getrandbits(32 * PICK_WORDS).to_bytes(4 * PICK_WORDS, "little")
        r = (np.frombuffer(who, np.uint32).reshape(n, -1),
             np.frombuffer(pick, np.uint32).reshape(n, -1), self.by_type, self.ntype)
        st, alt = self._state(n, stay, types), self._state(n, stay, types)
        run(steps, st, alt, self.m, r, (self.W, self.visits), self.P, arr,
            max_queue, self.frozen, self.reward)
        C, s = st[0], st[9]
        self.visitors += int(s[VISITORS])
        self.choices += int(s[CHOICES])
        self.nearest += int(s[NEAREST])
        return self._result(C[:, :in_run], s, arr, steps, late_from, in_run)

    def _result(self, C, s, arr, steps, late_from, arrivals):
        adm = C[ADMIT] >= 0
        wait = C[ADMIT] - C[ARRIVED]
        parked = C[PARKT] >= 0
        late_a, late_p = C[ADMIT] >= late_from, C[PARKT] >= late_from
        turned = int(s[TURNED])
        late_arr = arr[late_from:steps]
        late_ids = late_arr[late_arr >= 0]
        tl = int((C[ARRIVED][late_ids] < 0).sum())
        np_, search = int(parked.sum()), int(C[SEARCH][parked].sum())
        out = {"arrivals": arrivals, "admitted": int(adm.sum()), "turned_away": turned,
               "turned_away_pct": 100 * turned / arrivals if arrivals else 0,
               "queue_wait": _mean(wait[adm]), "drive_to_bay": search / np_ if np_ else 0,
               "blocked_steps": int(s[TOTBLOCK]),
               "occupancy": int(s[OCC]) / (steps * len(self.m[2])),
               "mean_queue_len": int(s[QTOT]) / steps, "max_queue_len": int(s[QMAX])}
        for i, t in enumerate(CAR_TYPES):
            out[f"wait_{t}"] = _mean(wait[adm & (C[TYPE] == i)])
        out["queue_wait_late"] = _mean(wait[late_a])
        out["drive_to_bay_late"] = _mean(C[SEARCH][late_p])
        out["turned_away_late"] = tl
        out["turned_away_pct_late"] = 100 * tl / len(late_ids) if len(late_ids) else 0
        comp = C[TYPE] == 1
        for key, mask in (("compact_in_s", parked & comp), ("compact_in_s_late", late_p & comp)):
            k = int(mask.sum())
            out[key] = 100 * int((C[KIND][mask] == 0).sum()) / k if k else 0
        return out
