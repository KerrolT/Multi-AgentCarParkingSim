import random
from statistics import mean

from agents import Car, Gate
from environment import (ALL_LAYOUTS, CAR_TYPES, CAR_WEIGHTS, PARK_TIME,
                         CarPark)

# Steps while the empty car park fills up. Metrics ending in _late only
# count what happens after this, so a run's start-up doesn't blur them.
WARMUP_STEPS = 150


class World:
    def __init__(self, max_queue, strategy, layout):
        self.car_park = CarPark(layout)
        self.gate = Gate(max_queue)
        self.strategy = strategy
        self.parked = 0
        self.total_search = 0
        self.total_blocked = 0
        self.t = 0                # current step, kept up to date by Simulation
        self.parked_log = []      # (step, search_steps, car type, bay kind)

    def record_parked(self, car):
        self.parked += 1
        self.total_search += car.search_steps
        self.parked_log.append((self.t, car.search_steps, car.type,
                                car.bay.kind))


class Simulation:
    """One simulation that you advance a step at a time.

    The experiment runner and the viewer both use this, so what you watch
    is exactly what gets measured.
    """

    def __init__(self, strategy_factory, seed, layout="baseline",
                 arrival_rate=0.3, max_queue=15, strategy=None,
                 late_from=WARMUP_STEPS, park_time=PARK_TIME):
        """strategy: pass an existing strategy object (e.g. one pre-trained
        on earlier runs) instead of building a fresh one from the factory."""
        self.grid = ALL_LAYOUTS[layout] if isinstance(layout, str) else layout
        self.park_time = park_time
        self.arrival_rate = arrival_rate
        self.rng = random.Random(seed)                    # arrivals only
        if strategy is None:
            strategy = strategy_factory(seed + 10_000)    # its own stream
        self.strategy = strategy
        self.strategy.start_episode()
        self.late_from = late_from
        self.arrivals_late = 0
        self.turned_away_late = 0
        self.world = World(max_queue, self.strategy, self.grid)
        self.world.sim = self     # lets a planner copy the whole simulation
        self.n_bays = len(self.world.car_park.bays)
        self.cars = []
        self.next_id = 0
        self.t = 0
        self.occupancy_total = 0
        self.queue_total = 0
        self.max_queue_seen = 0

    def step(self):
        """Advance the simulation by one time step."""
        self.arrive()
        self.advance()

    def arrive(self):
        """First half of a step: a car may arrive at the gate. The only
        part of a step that draws from the arrival stream."""
        world = self.world
        world.t = self.t
        late = self.t >= self.late_from
        if self.rng.random() < self.arrival_rate:
            car_type = self.rng.choices(CAR_TYPES, weights=CAR_WEIGHTS)[0]
            car = Car(self.next_id, car_type, self.rng.randint(*self.park_time))
            self.next_id += 1
            self.arrivals_late += late
            if world.gate.arrive(car):
                self.cars.append(car)
            else:
                self.turned_away_late += late

    def advance(self):
        """Second half of a step: the strategy, gate and cars act. A copy of
        the simulation taken in on_step() can be resumed with advance()
        (the lookahead planner does this)."""
        world = self.world
        self.strategy.on_step(world)
        world.gate.step(world)
        for car in self.cars:
            car.step(world)
        for car in self.cars:
            if car.state == "gone":
                world.total_blocked += car.blocked_steps
        self.cars = [c for c in self.cars if c.state != "gone"]

        self.occupancy_total += self.occupancy
        self.queue_total += self.queue_length
        self.max_queue_seen = max(self.max_queue_seen, self.queue_length)
        self.t += 1

    # handy read-only views, used by the viewer
    @property
    def occupancy(self):
        return self.world.car_park.occupancy()

    @property
    def queue_length(self):
        return len(self.world.gate.entry_queue)

    def result(self):
        """Metrics for the run so far."""
        g = self.world.gate
        steps = max(self.t, 1)
        all_waits = [w for ws in g.waits.values() for w in ws]
        result = {
            "arrivals": self.next_id,
            "admitted": g.admitted,
            "turned_away": g.turned_away,
            "turned_away_pct": (100 * g.turned_away / self.next_id
                                if self.next_id else 0),
            "queue_wait": mean(all_waits) if all_waits else 0,
            "drive_to_bay": (self.world.total_search / self.world.parked
                             if self.world.parked else 0),
            "blocked_steps": self.world.total_blocked,
            "occupancy": self.occupancy_total / (steps * self.n_bays),
            "mean_queue_len": self.queue_total / steps,
            "max_queue_len": self.max_queue_seen,
        }
        for car_type in CAR_TYPES:
            waits = g.waits.get(car_type, [])
            result[f"wait_{car_type}"] = mean(waits) if waits else 0

        # the same, counting only cars after the warm-up
        late_waits = [w for t, _, w in g.admit_log if t >= self.late_from]
        late_drives = [d for t, d, *_ in self.world.parked_log
                       if t >= self.late_from]
        result["queue_wait_late"] = mean(late_waits) if late_waits else 0
        result["drive_to_bay_late"] = mean(late_drives) if late_drives else 0
        result["turned_away_late"] = self.turned_away_late
        result["turned_away_pct_late"] = (100 * self.turned_away_late
                                          / self.arrivals_late
                                          if self.arrivals_late else 0)

        # % of parked compact cars that took a standard bay. Compact is the
        # only type with a fallback, and each one in an S bay is one bay
        # fewer for standard cars (60% of arrivals, S bays only)
        compact = [(t, kind) for t, _, car_type, kind in self.world.parked_log
                   if car_type == "compact"]
        late = [kind for t, kind in compact if t >= self.late_from]
        result["compact_in_s"] = _pct_standard([k for _, k in compact])
        result["compact_in_s_late"] = _pct_standard(late)
        return result


def _pct_standard(kinds):
    """% of the given bay kinds that are standard (S)."""
    return 100 * kinds.count("S") / len(kinds) if kinds else 0


def run_simulation(strategy_factory, seed, layout="baseline", steps=500,
                   arrival_rate=0.3, max_queue=15, verbose=False,
                   record_trace=False, strategy=None, late_from=WARMUP_STEPS,
                   park_time=PARK_TIME):
    """Run a whole simulation and return its metrics dictionary.

    layout: a name from ALL_LAYOUTS (or a list of strings).
    record_trace: also return a per-step trace under the key "trace".
    strategy: an existing strategy object to use (e.g. pre-trained).
    """
    sim = Simulation(strategy_factory, seed, layout, arrival_rate, max_queue,
                     strategy=strategy, late_from=late_from,
                     park_time=park_time)
    trace = []
    for t in range(steps):
        sim.step()
        if record_trace:
            trace.append({"t": t, "occupancy": sim.occupancy,
                          "queue": sim.queue_length,
                          "turned_away": sim.world.gate.turned_away})
        if verbose and t % 50 == 0:
            print(f"\nt={t}  parked={sim.occupancy}/{sim.n_bays}  "
                  f"queue={sim.queue_length}")
            print(sim.world.car_park.render())
    result = sim.result()
    if record_trace:
        result["trace"] = trace
    return result