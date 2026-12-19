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

    def distance(self, start, goal):
        """Number of steps from start to goal, ignoring other cars."""
        path = self.find_path(start, goal, set())
        return len(path) if path is not None else UNREACHABLE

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