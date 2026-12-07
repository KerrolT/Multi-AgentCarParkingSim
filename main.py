import random
from collections import deque


# ---------- Environment ----------

class CarPark:
    def __init__(self, n_bays):
        self.bays = [None] * n_bays

    def find_free_bay(self):
        for i, b in enumerate(self.bays):
            if b is None:
                return i
        return None

    def occupy(self, i, car): self.bays[i] = car
    def free(self, i): self.bays[i] = None
    def occupancy(self): return sum(b is not None for b in self.bays)


class World:
    """Holds everything agents can look at."""
    def __init__(self, n_bays, max_queue):
        self.car_park = CarPark(n_bays)
        self.gate = Gate(max_queue)


# ---------- Agents ----------

class Agent:
    def step(self, world):
        self.sense(world)
        self.decide()
        self.act(world)

    def sense(self, world): pass
    def decide(self): pass
    def act(self, world): pass


class Car(Agent):
    def __init__(self, car_id):
        self.id = car_id
        self.state = "queued"        # queued -> parked -> exiting -> gone
        self.bay = None
        self.time_left = random.randint(20, 100)
        self.wait_steps = 0
        self.intent = "stay"

    def decide(self):
        if self.state == "parked" and self.time_left <= 0:
            self.intent = "leave"
        else:
            self.intent = "stay"

    def act(self, world):
        if self.state == "queued":
            self.wait_steps += 1
        elif self.state == "parked":
            if self.intent == "leave":
                world.car_park.free(self.bay)
                self.bay = None
                self.state = "exiting"
                world.gate.request_exit(self)
            else:
                self.time_left -= 1


class Gate(Agent):
    def __init__(self, max_queue):
        self.entry_queue = deque()
        self.exit_queue = deque()
        self.max_queue = max_queue
        self.turned_away = 0
        self.admitted = 0
        self.total_wait = 0

    # called by the simulation / cars, not part of the step cycle
    def arrive(self, car):
        if len(self.entry_queue) >= self.max_queue:
            self.turned_away += 1
            return False
        self.entry_queue.append(car)
        return True

    def request_exit(self, car):
        self.exit_queue.append(car)

    # the agent cycle
    def sense(self, world):
        self.free_bay = world.car_park.find_free_bay()

    def decide(self):
        self.admit = bool(self.entry_queue) and self.free_bay is not None
        self.release = bool(self.exit_queue)

    def act(self, world):
        if self.admit:                      # one car in per step
            car = self.entry_queue.popleft()
            world.car_park.occupy(self.free_bay, car)
            car.bay = self.free_bay
            car.state = "parked"
            self.admitted += 1
            self.total_wait += car.wait_steps
        if self.release:                    # one car out per step
            car = self.exit_queue.popleft()
            car.state = "gone"


# ---------- Simulation ----------

def main():
    random.seed(42)                         # same run every time
    n_bays = 20
    world = World(n_bays=n_bays, max_queue=15)
    cars = []
    next_id = 0

    for t in range(500):
        # new arrival with 40% chance each step
        if random.random() < 0.4:
            car = Car(next_id)
            next_id += 1
            if world.gate.arrive(car):
                cars.append(car)

        world.gate.step(world)
        for car in cars:
            car.step(world)
        cars = [c for c in cars if c.state != "gone"]

        if t % 10 == 0:
            print(f"t={t:3d}  occupied={world.car_park.occupancy():2d}/{n_bays}  "
                  f"entry queue={len(world.gate.entry_queue):2d}  "
                  f"exit queue={len(world.gate.exit_queue):2d}")

    g = world.gate
    avg_wait = g.total_wait / g.admitted if g.admitted else 0
    print("\n--- Summary ---")
    print(f"Cars admitted:      {g.admitted}")
    print(f"Cars turned away:   {g.turned_away}")
    print(f"Average wait:       {avg_wait:.1f} steps")


if __name__ == "__main__":
    main()