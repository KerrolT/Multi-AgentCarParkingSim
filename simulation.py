import random
from statistics import mean

from agents import Car, Gate
from environment import CarPark, LAYOUTS, CAR_TYPES, CAR_WEIGHTS


class World:
    def __init__(self, max_queue, strategy, layout):
        self.car_park = CarPark(layout)
        self.gate = Gate(max_queue)
        self.strategy = strategy
        self.parked = 0
        self.total_search = 0
        self.total_blocked = 0

    def record_parked(self, car):
        self.parked += 1
        self.total_search += car.search_steps


class Simulation:
    """One simulation that you advance a step at a time.

    The experiment runner and the viewer both use this, so what you watch
    is exactly what gets measured.
    """

    def __init__(self, strategy_factory, seed, layout="baseline",
                 arrival_rate=0.3, max_queue=15):
        self.grid = LAYOUTS[layout] if isinstance(layout, str) else layout
        self.arrival_rate = arrival_rate
        self.rng = random.Random(seed)                    # arrivals only
        self.strategy = strategy_factory(seed + 10_000)   # its own stream
        self.world = World(max_queue, self.strategy, self.grid)
        self.n_bays = len(self.world.car_park.bays)
        self.cars = []
        self.next_id = 0
        self.t = 0
        self.occupancy_total = 0
        self.queue_total = 0
        self.max_queue_seen = 0

    def step(self):
        """Advance the simulation by one time step."""
        world = self.world
        if self.rng.random() < self.arrival_rate:
            car_type = self.rng.choices(CAR_TYPES, weights=CAR_WEIGHTS)[0]
            car = Car(self.next_id, car_type, self.rng.randint(20, 100))
            self.next_id += 1
            if world.gate.arrive(car):
                self.cars.append(car)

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
        return result


def run_simulation(strategy_factory, seed, layout="baseline", steps=500,
                   arrival_rate=0.3, max_queue=15, verbose=False,
                   record_trace=False):
    """Run a whole simulation and return its metrics dictionary.

    layout: a name from LAYOUTS (or a list of strings).
    record_trace: also return a per-step trace under the key "trace".
    """
    sim = Simulation(strategy_factory, seed, layout, arrival_rate, max_queue)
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