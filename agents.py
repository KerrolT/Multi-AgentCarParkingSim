from collections import deque


class Agent:
    def step(self, world):
        self.sense(world)
        self.decide()
        self.act(world)

    def sense(self, world): pass
    def decide(self): pass
    def act(self, world): pass


class Car(Agent):
    def __init__(self, car_id, car_type, park_time):
        self.id = car_id
        self.type = car_type
        self.state = "queued"    # queued, to_bay, parked, to_exit, exiting, gone
        self.pos = None
        self.bay = None
        self.time_left = park_time
        self.wait_steps = 0      # steps spent in the entry queue
        self.search_steps = 0    # steps spent driving to a bay
        self.blocked_steps = 0   # steps lost waiting for another car
        self.next_pos = None
        self.chosen = None
        self.leaving = False

    def sense(self, world):
        cp = world.car_park
        self.map = cp
        self.strategy = world.strategy
        self.exit_pos = cp.exit
        self.occupied = set(cp.cars_at) - {self.pos}
        if self.state == "to_bay" and self.bay is None:
            self.options = cp.free_compatible_bays(self.type)
        else:
            self.options = []

    def decide(self):
        self.next_pos = None
        self.chosen = None
        self.leaving = False
        goal = None

        if self.state == "to_bay":
            if self.bay is not None:
                goal = self.bay.pos
            elif self.options:
                self.chosen = self.strategy.choose(self, self.options, self.map)
                if self.chosen is not None:
                    goal = self.chosen.pos
        elif self.state == "parked":
            self.leaving = self.time_left <= 0
        elif self.state == "to_exit":
            goal = self.exit_pos

        if goal is not None:
            path = self.map.find_path(self.pos, goal, self.occupied)
            if path:
                self.next_pos = path[0]

    def act(self, world):
        cp = world.car_park

        if self.state == "queued":
            self.wait_steps += 1
            return
        if self.state == "parked":
            if self.leaving:
                self.state = "to_exit"
            else:
                self.time_left -= 1
            return
        if self.state == "exiting":
            return

        if self.state == "to_bay":
            self.search_steps += 1
            if self.bay is None:
                if self.chosen is not None and self.chosen.is_free():
                    self.chosen.reserved_by = self
                    self.bay = self.chosen
                else:
                    return

        if self.next_pos is None or self.next_pos in cp.cars_at:
            self.blocked_steps += 1
            return

        freed = self.move_to(cp, self.next_pos)
        if freed is not None:
            world.strategy.on_left(self, freed)

        if self.state == "to_bay" and self.pos == self.bay.pos:
            self.bay.reserved_by = None
            self.bay.occupant = self
            self.state = "parked"
            world.record_parked(self)
            world.strategy.on_parked(self, self.bay)
        elif self.state == "to_exit" and self.pos == cp.exit:
            self.state = "exiting"
            world.gate.request_exit(self)

    def move_to(self, cp, new_pos):
        """Moves one cell. Returns the bay that was just vacated, if any."""
        freed = None
        if cp.cars_at.get(self.pos) is self:
            del cp.cars_at[self.pos]
        if self.state == "to_exit" and self.bay is not None \
                and self.pos == self.bay.pos:
            freed = self.bay
            freed.occupant = None
            self.bay = None
        self.pos = new_pos
        if cp.is_road(new_pos):
            cp.cars_at[new_pos] = self
        return freed


class Gate(Agent):
    def __init__(self, max_queue):
        self.entry_queue = deque()
        self.exit_queue = deque()
        self.max_queue = max_queue
        self.turned_away = 0
        self.admitted = 0
        self.waits = {}          # car type -> list of waits
        self.admit_log = []      # (step, car type, wait) for each admitted car

    def arrive(self, car):
        if len(self.entry_queue) >= self.max_queue:
            self.turned_away += 1
            return False
        self.entry_queue.append(car)
        return True

    def request_exit(self, car):
        self.exit_queue.append(car)

    def sense(self, world):
        cp = world.car_park
        self.candidate = None
        if cp.entrance not in cp.cars_at:
            for car in self.entry_queue:
                if cp.free_compatible_bays(car.type):
                    self.candidate = car
                    break

    def decide(self):
        self.admit = self.candidate is not None
        self.release = bool(self.exit_queue)

    def act(self, world):
        cp = world.car_park
        if self.admit:
            car = self.candidate
            self.entry_queue.remove(car)
            car.pos = cp.entrance
            cp.cars_at[cp.entrance] = car
            car.state = "to_bay"
            self.admitted += 1
            self.waits.setdefault(car.type, []).append(car.wait_steps)
            self.admit_log.append((world.t, car.type, car.wait_steps))
        if self.release:
            car = self.exit_queue.popleft()
            cp.cars_at.pop(car.pos, None)
            car.state = "gone"