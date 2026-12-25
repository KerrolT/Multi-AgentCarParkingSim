"""Signal check: can a car's reward tell it which bay type was better?

Run before building the car learners. At every choice (after the start-up
period) where a compact car could take a compact (C) or a standard (S) bay,
the same future is replayed three times:

  C     it takes the nearest compact bay
  S     it takes the nearest standard bay
  none  it was never there

From these, for each reward a learner could be given:
  selfish     its own drive time
  shared      everyone's traffic cost after the choice
  own impact  that cost minus the cost in the "none" replay

  signal  mean cost of S minus C (positive = taking S is worse)
  noise   how much the reward varies between choices, after allowing for
          what the driver can see (free S and C bays, queue length)
  choices needed   for one driver to detect the signal (80% power, 5% level,
          half its choices each way). A best case: real learners explore less.

Shared and own impact have the same signal by construction, because the
"none" cost cancels in S minus C. Only their noise differs.

The other cars follow a fixed rule (the behaviours below), since the signal
may depend on what everyone else does.

  python signal_check.py                 30 seeds, all layouts, rates 0.2/0.25
  python signal_check.py --quick         4 seeds, baseline only, rate 0.2
  python signal_check.py --large         the larger car park, 30 seeds
  python signal_check.py --from latest   reprint the newest run's tables
"""
import argparse
import copy

import cli
from environment import LARGE, LAYOUTS
from metrics import bootstrap_ci, load_rows, new_run_folder, save_rows
from planner import LookaheadPlanner
from progress import parallel_map
from simulation import WARMUP_STEPS, run_simulation
from statistics import fmean
from strategies import STRATEGIES

BEHAVIOURS = ["own_type_nearest", "nearest_entrance", "random"]
RATES = [0.2, 0.25]
SEEDS = 30
HORIZONS = [30, 60, 120, 200]      # steps of traffic charged to a choice
LARGE_HORIZONS = [60, 120, 200, 300]    # longer stays, so effects may last
LABEL = "signal"
RUN_CSV = f"*_{LABEL}_*.csv"
BUDGET = 200                       # choices per driver in the planned design


class Probe(LookaheadPlanner):
    """Follows a base rule exactly, and at each compact car's real choice
    records what each option would have cost."""

    def __init__(self, seed, base, horizons=HORIZONS, late_from=WARMUP_STEPS):
        super().__init__(seed, base=base, oracle=True)
        self.horizons = horizons
        self.late_from = late_from
        self.records = []
        self.probed = set()         # cars already recorded (one row each)

    def _decision_possible(self, world):
        """Copying is slow, so only copy when a compact car is about to be
        let in: cars choose in the step they enter. (The gate asks itself
        the same question straight after this.)"""
        if world.t < self.late_from:
            return False
        world.gate.sense(world)
        car = world.gate.candidate
        return ((car is not None and car.type == "compact")
                or any(c.state == "to_bay" and c.bay is None
                       for c in world.car_park.cars_at.values()))

    def choose(self, car, options, cp):
        if self.rolling:
            return super().choose(car, options, cp)
        if (car.type == "compact" and car.id not in self.probed
                and self._snapshot is not None
                and self._snapshot.t >= self.late_from):
            nearest = {}
            for b in sorted(options, key=lambda b: cp.distance(car.pos, b.pos)):
                nearest.setdefault(b.kind, b)
            if len(nearest) == 2:
                self.probed.add(car.id)
                self._record(car, options, nearest)
        pick = self.base.choose(car, options, cp)
        self._made[car.id] = pick.pos
        return pick

    def _record(self, car, options, nearest):
        row = {"t": self._snapshot.t, "car": car.id,
               "free_S": sum(b.kind == "S" for b in options),
               "free_C": sum(b.kind == "C" for b in options),
               "queue": len(self._snapshot.world.gate.entry_queue)}
        for name, bay in (("C", nearest["C"]), ("S", nearest["S"]),
                          ("none", None)):
            costs, drive = self.replay(car.id, bay)
            for h in self.horizons:
                row[f"cost_{name}_{h}"] = costs[h - 1]
            if bay is not None:
                row[f"drive_{name}"] = drive
        self.records.append(row)

    def replay(self, car_id, bay):
        """Plays the real future with this car sent to bay, or with the car
        removed (bay=None). Returns the running traffic cost after each step
        and the car's own drive time."""
        sim = copy.deepcopy(self._snapshot)
        me = sim.strategy
        me.rolling = True
        me.forced = dict(self._made)
        gate, cp = sim.world.gate, sim.world.car_park
        car = next(c for c in sim.cars if c.id == car_id)
        if bay is not None:
            me.forced[car_id] = bay.pos
        else:
            sim.cars.remove(car)
            if car in gate.entry_queue:
                gate.entry_queue.remove(car)
            if cp.cars_at.get(car.pos) is car:
                del cp.cars_at[car.pos]
        turned, total, costs = gate.turned_away, 0.0, []
        sim.advance()                # finish the current step
        for step in range(max(self.horizons)):
            if step:
                sim.step()
            driving = sum(c.state == "to_bay" for c in cp.cars_at.values())
            total += len(gate.entry_queue) + driving
            costs.append(total + self.turned_away_cost
                         * (gate.turned_away - turned))
        return costs, car.search_steps


def _run_one(job):
    behaviour, layout, rate, seed = job
    base = STRATEGIES[behaviour](seed + 10_000)
    if layout == LARGE["layout"]:
        probe = Probe(seed + 10_000, base, LARGE_HORIZONS, LARGE["late_from"])
        kw = {**LARGE, "arrival_rate": rate}
    else:
        probe = Probe(seed + 10_000, base)
        kw = dict(layout=layout, arrival_rate=rate)
    run_simulation(None, seed, strategy=probe, **kw)
    return [{"layout": layout, "rate": rate, "behaviour": behaviour,
             "seed": seed, **r} for r in probe.records]


def _noise(rows, c_values, s_values):
    """Spread of a reward around what the choice and the visible state
    predict (a linear fit), so predictable variation isn't called noise."""
    import numpy as np
    state = np.array([[1, r["free_S"], r["free_C"], r["queue"]] for r in rows],
                     dtype=float)
    n = len(rows)
    x = np.vstack([np.hstack([state, np.zeros((n, 1))]),
                   np.hstack([state, np.ones((n, 1))])])
    y = np.array(list(c_values) + list(s_values), dtype=float)
    fit = np.linalg.lstsq(x, y, rcond=None)[0]
    return float(np.std(y - x @ fit))


def choices_needed(signal, noise):
    """Choices for a two-sided 5% test with 80% power, split evenly."""
    if signal == 0:
        return float("inf")
    return 4 * ((1.96 + 0.84) * noise / signal) ** 2


def analyse(rows, horizon):
    """Signal, its 95% interval (resampling whole runs, because choices in
    one run share traffic) and each reward's noise."""
    c = [r[f"cost_C_{horizon}"] for r in rows]
    s = [r[f"cost_S_{horizon}"] for r in rows]
    none = [r[f"cost_none_{horizon}"] for r in rows]
    runs = {}
    for r, a, b in zip(rows, c, s):
        runs.setdefault(r["seed"], []).append(b - a)
    lo, hi = bootstrap_ci([fmean(v) for v in runs.values()])
    signal = fmean(fmean(v) for v in runs.values())
    return {"signal": signal, "lo": lo, "hi": hi,
            "shared": _noise(rows, c, s),
            "impact": _noise(rows, [a - n for a, n in zip(c, none)],
                             [b - n for b, n in zip(s, none)])}


def _count(n):
    return ">99999" if n > 99_999 else f"{n:.0f}"


def report(rows):
    cells = sorted({(r["rate"], r["layout"], r["behaviour"]) for r in rows})
    print(f"\nTraffic cost of taking S instead of C (car-steps). "
          f"* = interval excludes 0. Planned budget: {BUDGET} choices per driver.")
    print(f"{'rate':>4s} {'layout':18s}{'others follow':18s}{'n':>5s}{'steps':>6s}"
          f"{'signal':>8s}   {'95% interval':>17s} "
          f"{'noise:shared':>13s}{'impact':>8s} {'need:shared':>12s}{'impact':>8s}")
    print("-" * 126)
    for rate, layout, behaviour in cells:
        sub = [r for r in rows if (r["rate"], r["layout"], r["behaviour"])
               == (rate, layout, behaviour)]
        for h in sorted(int(k.rsplit("_", 1)[1]) for k in sub[0]
                        if k.startswith("cost_C_")):
            a = analyse(sub, h)
            star = "*" if a["lo"] > 0 or a["hi"] < 0 else " "
            print(f"{rate:4.2f} {layout:18s}{behaviour:18s}{len(sub):5d}{h:6d}"
                  f"{a['signal']:+8.1f}{star}  [{a['lo']:+7.1f}, {a['hi']:+7.1f}] "
                  f"{a['shared']:13.1f}{a['impact']:8.1f} "
                  f"{_count(choices_needed(a['signal'], a['shared'])):>12s}"
                  f"{_count(choices_needed(a['signal'], a['impact'])):>8s}")
        drive = fmean(r["drive_S"] - r["drive_C"] for r in sub)
        print(f"     {'':18s}{'':18s} own drive time, S minus C: {drive:+.1f} steps")

    print("\nDoes it depend on free standard bays? (signal over 120 steps, "
          "all behaviours)")
    for rate, layout in sorted({(r["rate"], r["layout"]) for r in rows}):
        parts = []
        for name, lo, hi in (("1", 1, 1), ("2-3", 2, 3), ("4+", 4, 99)):
            d = [r["cost_S_120"] - r["cost_C_120"] for r in rows
                 if r["rate"] == rate and r["layout"] == layout
                 and lo <= r["free_S"] <= hi]
            parts.append(f"{name} free: {fmean(d):+6.1f} (n={len(d)})" if d
                         else f"{name} free: none")
        print(f"  {rate:4.2f} {layout:18s}" + "   ".join(parts))


def main(argv=None):
    p = argparse.ArgumentParser(description="Reward signal check.")
    p.add_argument("--quick", action="store_true",
                   help="4 seeds, baseline, rate 0.2, saved in results/quick/")
    p.add_argument("--from", dest="from_", metavar="FOLDER",
                   help="reprint tables from a saved run: 'latest' or a folder")
    p.add_argument("--layouts", type=cli._names)
    p.add_argument("--rates", type=lambda s: [float(x) for x in s.split(",")])
    p.add_argument("--seeds", type=int, metavar="N")
    p.add_argument("--large", action="store_true",
                   help="the larger car park, at its own settings")
    args = p.parse_args(argv)

    parent = cli.results_parent("signal", args.quick)
    if args.from_:
        folder = cli.find_run(args.from_, parent, RUN_CSV)
        report(cli.keep_rows(load_rows(cli.find_csv(folder, RUN_CSV)),
                             layouts=args.layouts))
        return
    if args.large:
        args.rates = args.rates or [LARGE["arrival_rate"]]
    layouts = [LARGE["layout"]] if args.large else cli.pick(
                       list(LAYOUTS),
                       args.layouts or (["baseline"] if args.quick else None),
                       "layouts")
    jobs = [(b, layout, rate, seed) for layout in layouts
            for rate in (args.rates or (RATES[:1] if args.quick else RATES))
            for b in BEHAVIOURS
            for seed in range(args.seeds or (4 if args.quick else SEEDS))]
    rows = [r for rs in parallel_map(_run_one, jobs, LABEL) for r in rs]
    print(f"Saved {save_rows(rows, LABEL, new_run_folder(parent))}")
    report(rows)


if __name__ == "__main__":
    main()
