from collections import deque

# '#' wall, '.' road, 'E' entrance, 'X' exit
# S standard bay, C compact bay, V EV bay, D disabled bay
# Every layout has 22 bays so they can be compared fairly.
LAYOUTS = {
    # the Phase 3/4 layout: S8 C6 V4 D4
    "baseline": [
        "#############",
        "#SSSSCCCVVDD#",
        "#...........#",
        "E...........X",
        "#...........#",
        "#SSSSCCCVVDD#",
        "#############",
    ],
    # bays roughly in proportion to demand (60/20/12/8 %): S13 C4 V3 D2
    "proportional": [
        "#############",
        "#SSSSSSSCCVD#",
        "#...........#",
        "E...........X",
        "#...........#",
        "#SSSSSSCCVVD#",
        "#############",
    ],
    # standard bays on one side, specialist bays on the other: S11 C5 V3 D3
    "split": [
        "#############",
        "#SSSSSSSSSSS#",
        "#...........#",
        "E...........X",
        "#...........#",
        "#CCCCCVVVDDD#",
        "#############",
    ],
    # Baseline with entrance and exit swapped to distinguish
    # leftmost-bay selection from nearest-entrance selection.
    "reversed_baseline": [
        "#############",
        "#SSSSCCCVVDD#",
        "#...........#",
        "X...........E",
        "#...........#",
        "#SSSSCCCVVDD#",
        "#############",
    ],
}
LAYOUT = LAYOUTS["baseline"]    # default, kept for older code

# The larger final test: 48 bays, S28 C10 V6 D4. Kept out of LAYOUTS because it
# has its own settings and the experiments on the four small layouts don't use
# it. Cars stay longer here: with short stays traffic is the limit, not bays,
# and then it makes no difference who takes which bay.
LARGE_LAYOUT = [
    "##################",
    "###SSSSSSSCCCVD###",
    "#................#",
    "#................#",
    "E..SSSSSSSCCVVD..#",
    "#..SSSSSSSCCVVD..X",
    "#................#",
    "#................#",
    "###SSSSSSSCCCVD###",
    "##################",
]
ALL_LAYOUTS = {**LAYOUTS, "large": LARGE_LAYOUT}
# pass as run_simulation(..., **LARGE)
LARGE = dict(layout="large", steps=1500, arrival_rate=0.2, max_queue=30,
             park_time=(60, 300), late_from=450)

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
PARK_TIME = (20, 100)          # shortest and longest stay, in steps

UNREACHABLE = 10 ** 9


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
        # The map never changes, so routing data is worked out once here.
        # Neighbour lists keep DIRS order: BFS breaks ties between equally
        # short routes by that order, so changing it would change results.
        self.road = frozenset((r, c) for r in range(self.rows)
                              for c in range(self.cols)
                              if layout[r][c] in ".EX")
        self.neighbours = {}
        for r in range(self.rows):
            for c in range(self.cols):
                self.neighbours[(r, c)] = tuple(
                    (r + dr, c + dc) for dr, dc in DIRS
                    if 0 <= r + dr < self.rows and 0 <= c + dc < self.cols)
        self._distance_cache = {}

    def is_road(self, pos):
        return pos in self.road

    def free_compatible_bays(self, car_type):
        kinds = COMPATIBLE[car_type]
        return [b for b in self.bays.values()
                if b.kind in kinds and b.is_free()]

    def occupancy(self):
        return sum(b.occupant is not None for b in self.bays.values())

    def find_path(self, start, goal, blocked):
        """Breadth-first search. Returns the list of cells to walk through
        (excluding start, including goal), or None if there is no route.

        Cells other than the goal must be road and not in blocked. The
        search stops as soon as the goal is first reached: its parent is
        fixed then, so searching on could not change the route."""
        if start == goal:
            return []
        road = self.road
        neighbours = self.neighbours
        frontier = deque([start])
        came_from = {start: None}
        found = False
        while frontier and not found:
            cur = frontier.popleft()
            for nxt in neighbours[cur]:
                if nxt in came_from:
                    continue
                if nxt == goal:
                    came_from[nxt] = cur
                    found = True
                    break
                if nxt not in road or nxt in blocked:
                    continue
                came_from[nxt] = cur
                frontier.append(nxt)
        if not found:
            return None
        path = []
        cur = goal
        while cur != start:
            path.append(cur)
            cur = came_from[cur]
        path.reverse()
        return path

    def distance(self, start, goal):
        """Number of steps from start to goal, ignoring other cars.
        Depends only on the fixed map, so each answer is cached."""
        key = (start, goal)
        d = self._distance_cache.get(key)
        if d is None:
            path = self.find_path(start, goal, frozenset())
            d = len(path) if path is not None else UNREACHABLE
            self._distance_cache[key] = d
        return d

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