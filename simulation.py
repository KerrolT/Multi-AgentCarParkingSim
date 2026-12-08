import random
from statistics import mean, stdev

from agents import Car, Gate
from environment import CarPark, LAYOUT, CAR_TYPES, CAR_WEIGHTS


class World:
    def __init__(self, max_queue, strategy):
        self.car_park = CarPark(LAYOUT)
        self.gate = Gate(max_queue)
        self.strategy = strategy
        self.parked = 0
        self.total_search = 0

    def record_parked(self, car):
        self.parked += 1
        self.total_search += car.search_steps


def run_simulation(strategy_factory, seed, steps=500, arrival_rate=0.3,
                   max_queue=15, verbose=False):
    """One run. Returns a dictionary of results."""
    rng = random.Random(seed)                       # arrivals only
    strategy = strategy_factory(seed + 10_000)      # the strategy's own stream
    world = World(max_queue, strategy)
    cars = []
    next_id = 0
    occupancy_total = 0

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
        cars = [c for c in cars if c.state != "gone"]

        occupancy_total += world.car_park.occupancy()
        if verbose and t % 50 == 0:
            cp = world.car_park
            print(f"\nt={t}  parked={cp.occupancy()}/{len(cp.bays)}  "
                  f"queue={len(world.gate.entry_queue)}")
            print(cp.render())

    g = world.gate
    all_waits = [w for ws in g.waits.values() for w in ws]
    std_waits = g.waits.get("standard", [])
    return {
        "queue_wait": mean(all_waits) if all_waits else 0,
        "standard_wait": mean(std_waits) if std_waits else 0,
        "drive_to_bay": world.total_search / world.parked if world.parked else 0,
        "turned_away": g.turned_away,
        "occupancy": occupancy_total / (steps * len(world.car_park.bays)),
    }


def compare(strategies, seeds, **kwargs):
    """Runs every strategy on the same seeds and prints a table."""
    seeds = list(seeds)
    print(f"{len(seeds)} runs per strategy\n")
    header = (f"{'strategy':18s}{'queue wait':>16s}{'standard wait':>16s}"
              f"{'drive to bay':>14s}{'turned away':>13s}{'occupancy':>11s}")
    print(header)
    print("-" * len(header))

    for name, factory in strategies.items():
        runs = [run_simulation(factory, s, **kwargs) for s in seeds]

        def col(key):
            values = [r[key] for r in runs]
            return mean(values), (stdev(values) if len(values) > 1 else 0)

        qw, qw_sd = col("queue_wait")
        sw, sw_sd = col("standard_wait")
        db, _ = col("drive_to_bay")
        ta, _ = col("turned_away")
        oc, _ = col("occupancy")
        print(f"{name:18s}{qw:9.1f} ±{qw_sd:4.1f}{sw:9.1f} ±{sw_sd:4.1f}"
              f"{db:14.1f}{ta:13.1f}{oc:10.0%} ")