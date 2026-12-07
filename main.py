import random
from collections import deque


# ---------- Layout and constants ----------

# '#' wall, '.' road, 'E' entrance, 'X' exit
# S standard bay, C compact bay, V EV bay, D disabled bay
LAYOUT = [
    "#############",
    "#SSSSCCCVVDD#",
    "#...........#",
    "E...........X",
    "#...........#",
    "#SSSSCCCVVDD#",
    "#############",
]

DIRS = [(-1, 0), (1, 0), (0, -1), (0, 1)]   # up, down, left, right

# which bay types each car type may use (first = preferred)
COMPATIBLE = {
    "standard": ["S"],
    "compact": ["C", "S"],     # compact cars may fall back to standard bays
    "ev": ["V"],
    "disabled": ["D"],
}
CAR_TYPES = ["standard", "compact", "ev", "disabled"]
CAR_WEIGHTS = [60, 20, 12, 8]


# ---------- Environment ----------

class Bay:
    def __init__(self, pos, kind):
        self.pos = pos
        self.kind = kind
        self.occupant = None
        self.reserved_by = None

    def is_free(self):
        return self.occupant is None and self.reserved_by is None


class CarPark:
    def __init__(self, layout):
        self.layout = layout
        self.rows = len(layout)
        self.cols = len(layout[0])
        self.bays = {}          # (row, col) -> Bay
        self.cars_at = {}       # (row, col) -> Car, road cells only
        self.entrance = None
        self.exit = None
        for r, row in enumerate(layout):
            for c, ch in enumerate(row):
                if ch in "SCVD":
                    self.bays[(r, c)] = Bay((r, c), ch)
                elif ch == "E":
                    self.entrance = (r, c)
                elif ch == "X":
                    self.exit = (r, c)

    def is_road(self, pos):
        r, c = pos
        return (0 <= r < self.rows and 0 <= c < self.cols
                and self.layout[r][c] in ".EX")

    def free_compatible_bays(self, car_type):
        kinds = COMPATIBLE[car_type]
        return [b for b in self.bays.values()
                if b.kind in kinds and b.is_free()]

    def occupancy(self):
        return sum(b.occupant is not None for b in self.bays.values())

    def find_path(self, start, goal, blocked):
        """Breadth-first search. Returns the list of cells to walk through
        (excluding start, including goal), or None if there is no route."""
        frontier = deque([start])
        came_from = {start: None}
        while frontier:
            cur = frontier.popleft()
            if cur == goal:
                break
            for dr, dc in DIRS:
                nxt = (cur[0] + dr, cur[1] + dc)
                if nxt in came_from:
                    continue
                if nxt != goal and (not self.is_road(nxt) or nxt in blocked):
                    continue
                came_from[nxt] = cur
                frontier.append(nxt)
        if goal not in came_from:
            return None
        path = []
        cur = goal
        while cur != start:
            path.append(cur)
            cur = came_from[cur]
        path.reverse()
        return path

    def render(self):
        lines = []
        for r, row in enumerate(self.layout):
            line = ""
            for c, ch in enumerate(row):
                pos = (r, c)
                if pos in self.cars_at:
                    line += "@"
                elif pos in self.bays:
                    bay = self.bays[pos]
                    if bay.occupant is not None:
                        line += bay.kind.lower()
                    elif bay.reserved_by is not None:
                        line += "~"
                    else:
                        line += bay.kind
                else:
                    line += ch
            lines.append(line)
        return "\n".join(lines)


class World:
    def __init__(self, max_queue):
        self.car_park = CarPark(LAYOUT)
        self.gate = Gate(max_queue)
        self.parked = 0
        self.total_search = 0

    def record_parked(self, car):
        self.parked += 1
        self.total_search += car.search_steps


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
    def __init__(self, car_id, car_type):
        self.id = car_id
        self.type = car_type
        self.state = "queued"    # queued, to_bay, parked, to_exit, exiting, gone
        self.pos = None
        self.bay = None
        self.time_left = random.randint(20, 100)
        self.wait_steps = 0      # steps spent in the entry queue
        self.search_steps = 0    # steps spent driving to a bay
        self.blocked_steps = 0   # steps lost waiting for another car
        self.next_pos = None
        self.chosen = None
        self.leaving = False

    def sense(self, world):
        cp = world.car_park
        self.map = cp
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
            else:
                self.chosen = self._nearest(self.options)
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

    def _nearest(self, bays):
        best, best_len = None, None
        for bay in bays:
            path = self.map.find_path(self.pos, bay.pos, set())
            if path and (best is None or len(path) < best_len):
                best, best_len = bay, len(path)
        return best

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
        self.move_to(cp, self.next_pos)

        if self.state == "to_bay" and self.pos == self.bay.pos:
            self.bay.reserved_by = None
            self.bay.occupant = self
            self.state = "parked"
            world.record_parked(self)
        elif self.state == "to_exit" and self.pos == cp.exit:
            self.state = "exiting"
            world.gate.request_exit(self)

    def move_to(self, cp, new_pos):
        if cp.cars_at.get(self.pos) is self:
            del cp.cars_at[self.pos]
        if self.state == "to_exit" and self.bay is not None \
                and self.pos == self.bay.pos:
            self.bay.occupant = None
            self.bay = None
        self.pos = new_pos
        if cp.is_road(new_pos):
            cp.cars_at[new_pos] = self


class Gate(Agent):
    def __init__(self, max_queue):
        self.entry_queue = deque()
        self.exit_queue = deque()
        self.max_queue = max_queue
        self.turned_away = 0
        self.admitted = 0
        self.waits = {}          # car type -> list of waits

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
        if self.release:
            car = self.exit_queue.popleft()
            cp.cars_at.pop(car.pos, None)
            car.state = "gone"


# ---------- Simulation ----------

def main():
    random.seed(42)
    world = World(max_queue=15)
    cars = []
    next_id = 0

    for t in range(500):
        if random.random() < 0.3:
            car = Car(next_id, random.choices(CAR_TYPES, weights=CAR_WEIGHTS)[0])
            next_id += 1
            if world.gate.arrive(car):
                cars.append(car)

        world.gate.step(world)
        for car in cars:
            car.step(world)
        cars = [c for c in cars if c.state != "gone"]

        if t % 50 == 0:
            cp = world.car_park
            print(f"\nt={t}  parked={cp.occupancy()}/{len(cp.bays)}  "
                  f"queue={len(world.gate.entry_queue)}")
            print(cp.render())

    g = world.gate
    print("\n--- Summary ---")
    print(f"Cars admitted:     {g.admitted}")
    print(f"Cars turned away:  {g.turned_away}")
    all_waits = [w for ws in g.waits.values() for w in ws]
    if all_waits:
        print(f"Average queue wait: {sum(all_waits) / len(all_waits):.1f} steps")
    for kind, ws in sorted(g.waits.items()):
        print(f"  {kind:9s} n={len(ws):3d}  avg wait {sum(ws) / len(ws):.1f}")
    if world.parked:
        print(f"Average drive to bay: {world.total_search / world.parked:.1f} steps")


if __name__ == "__main__":
    main()