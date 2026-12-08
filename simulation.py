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


def run_simulation(strategy_factory, seed, layout="baseline", steps=500,
                   arrival_rate=0.3, max_queue=15, verbose=False,
                   record_trace=False):
    """One run. Returns a dictionary of results.

    layout: a name from LAYOUTS (or a list of strings).
    record_trace: also return a per-step trace under the key "trace".
    """
    grid = LAYOUTS[layout] if isinstance(layout, str) else layout
    rng = random.Random(seed)                       # arrivals only
    strategy = strategy_factory(seed + 10_000)      # the strategy's own stream
    world = World(max_queue, strategy, grid)
    n_bays = len(world.car_park.bays)
    cars = []
    next_id = 0
    occupancy_total = 0
    queue_total = 0
    max_queue_seen = 0
    trace = []

    for t in range(steps):
        if rng.random() < arrival_rate:
            car_type = rng.choices(CAR_TYPES, weights=CAR_WEIGHTS)[0]
            car = Car(next_id, car_type, rng.randint(20, 100))
            next_id += 1
            if world.gate.arrive(car):
                cars.append(car)

        strategy.on_step(world)
        world.gate.step(world)
        for car in cars:
            car.step(world)
        for car in cars:
            if car.state == "gone":
                world.total_blocked += car.blocked_steps
        cars = [c for c in cars if c.state != "gone"]

        occ = world.car_park.occupancy()
        qlen = len(world.gate.entry_queue)
        occupancy_total += occ
        queue_total += qlen
        max_queue_seen = max(max_queue_seen, qlen)
        if record_trace:
            trace.append({"t": t, "occupancy": occ, "queue": qlen,
                          "turned_away": world.gate.turned_away})
        if verbose and t % 50 == 0:
            print(f"\nt={t}  parked={occ}/{n_bays}  queue={qlen}")
            print(world.car_park.render())

    g = world.gate
    all_waits = [w for ws in g.waits.values() for w in ws]
    result = {
        "arrivals": next_id,
        "admitted": g.admitted,
        "turned_away": g.turned_away,
        "turned_away_pct": 100 * g.turned_away / next_id if next_id else 0,
        "queue_wait": mean(all_waits) if all_waits else 0,
        "drive_to_bay": world.total_search / world.parked if world.parked else 0,
        "blocked_steps": world.total_blocked,
        "occupancy": occupancy_total / (steps * n_bays),
        "mean_queue_len": queue_total / steps,
        "max_queue_len": max_queue_seen,
    }
    for car_type in CAR_TYPES:
        waits = g.waits.get(car_type, [])
        result[f"wait_{car_type}"] = mean(waits) if waits else 0
    if record_trace:
        result["trace"] = trace
    return result