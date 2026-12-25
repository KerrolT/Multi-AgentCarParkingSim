"""A live view of the car park simulation.

    python viewer.py
    python viewer.py --strategy nearest_exit --layout split --seed 3
    python viewer.py --layout large --speed 50
    python viewer.py --layout large --strategy drivers_impact

The drivers_ strategies are trained drivers (see trained.py), frozen: they no
longer explore or learn.

Needs pygame:  pip install pygame
"""
import argparse
from collections import deque

import pygame

from environment import ALL_LAYOUTS, LARGE
from simulation import Simulation
from strategies import STRATEGIES
from trained import NAMES, load_pool

# the trained drivers come straight after the first rule, so S reaches them soon
first, *others = STRATEGIES
STRATEGY_NAMES = [first, *NAMES, *others]

# ---------- sizes ----------
GRID_W, GRID_H = 828, 460    # space for the car park; cells scale to fit it
MAX_CELL = 52                # biggest cell, in pixels
GRID_X, GRID_Y = 20, 96      # where the grid starts
PANEL_W = 270                # width of the side panel
HISTORY_LEN = 400            # steps shown in the history graph
HISTORY_H = 120              # height of the history graph
SPEEDS = [1, 2, 5, 10, 20, 50, 100, 200]    # simulation steps per second

# ---------- colours ----------
BG = (244, 244, 241)
INK = (34, 34, 38)
MUTED = (115, 115, 120)
ROAD = (221, 221, 216)
WALL = (66, 66, 72)
GRID_LINE = (198, 198, 192)
PANEL = (255, 255, 255)
PANEL_LINE = (214, 214, 208)
OCCUPANCY_LINE = (50, 50, 60)
QUEUE_LINE = (214, 96, 77)
WARNING = (200, 60, 50)

TYPE_COLOURS = {
    "standard": (76, 120, 168),    # blue
    "compact": (84, 162, 75),      # green
    "ev": (242, 177, 52),          # amber
    "disabled": (178, 121, 162),   # purple
}
TYPE_LETTERS = {"standard": "S", "compact": "C", "ev": "V", "disabled": "D"}
KIND_TO_TYPE = {"S": "standard", "C": "compact", "V": "ev", "D": "disabled"}


def tint(colour, amount=0.8):
    """Mix a colour with white. 0 = unchanged, 1 = white."""
    return tuple(int(v + (255 - v) * amount) for v in colour)


def shade(colour, amount=0.35):
    """Darken a colour. 0 = unchanged, 1 = black."""
    return tuple(int(v * (1 - amount)) for v in colour)


def label_colour(background):
    """Dark or white text, whichever is easier to read on this colour."""
    r, g, b = background
    return INK if 0.299 * r + 0.587 * g + 0.114 * b > 150 else (255, 255, 255)


class Viewer:
    def __init__(self, strategy="nearest_entrance", layout="baseline",
                 seed=0, speed=10):
        pygame.init()
        self.strategy_names = STRATEGY_NAMES
        self.layout_names = list(ALL_LAYOUTS)
        self.strategy_name = strategy
        self.layout_name = layout
        self.seed = seed
        self.speed_index = SPEEDS.index(speed) if speed in SPEEDS else 3
        self.paused = False
        self.accum = 0.0          # fractional steps carried between frames
        self.running = True
        self.history = deque(maxlen=HISTORY_LEN)

        # one window size for every layout, so it never has to resize
        self.history_y = GRID_Y + GRID_H + 34
        self.panel_x = GRID_X + GRID_W + 20
        self.width = self.panel_x + PANEL_W + 20
        self.height = max(self.history_y + HISTORY_H + 20, 620)

        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Multi-agent car park simulation")
        self.font_big = pygame.font.Font(None, 30)
        self.font = pygame.font.Font(None, 22)
        self.font_small = pygame.font.Font(None, 18)
        self.clock = pygame.time.Clock()
        self.new_sim()

    # ---------- simulation control ----------

    def new_sim(self):
        """Start a fresh simulation with the current settings."""
        settings = {"layout": self.layout_name}
        if self.layout_name == LARGE["layout"]:
            # the same demand, queue limit and stays as its experiments
            settings = {k: v for k, v in LARGE.items() if k != "steps"}
        if self.strategy_name in NAMES:
            settings["strategy"] = load_pool(self.strategy_name, self.layout_name)
        self.sim = Simulation(STRATEGIES.get(self.strategy_name), self.seed,
                              **settings)
        rows, cols = len(self.sim.grid), len(self.sim.grid[0])
        self.cell = min(MAX_CELL, GRID_W // cols, GRID_H // rows)
        self.grid_x = GRID_X + (GRID_W - cols * self.cell) // 2
        self.grid_y = GRID_Y + (GRID_H - rows * self.cell) // 2
        self.history.clear()
        self.accum = 0.0

    def advance(self, n=1):
        for _ in range(n):
            self.sim.step()
            self.history.append((self.sim.occupancy, self.sim.queue_length))

    def handle_key(self, key):
        if key in (pygame.K_ESCAPE, pygame.K_q):
            self.running = False
        elif key == pygame.K_SPACE:
            self.paused = not self.paused
        elif key == pygame.K_RIGHT:
            if self.paused:
                self.advance(1)
        elif key == pygame.K_UP:
            self.speed_index = min(self.speed_index + 1, len(SPEEDS) - 1)
        elif key == pygame.K_DOWN:
            self.speed_index = max(self.speed_index - 1, 0)
        elif key == pygame.K_s:
            i = self.strategy_names.index(self.strategy_name)
            self.strategy_name = self.strategy_names[(i + 1) % len(self.strategy_names)]
            self.new_sim()          # same seed, so the same cars arrive
        elif key == pygame.K_l:
            i = self.layout_names.index(self.layout_name)
            self.layout_name = self.layout_names[(i + 1) % len(self.layout_names)]
            self.new_sim()
        elif key == pygame.K_r:
            self.new_sim()
        elif key == pygame.K_n:
            self.seed += 1
            self.new_sim()

    def run(self):
        while self.running:
            dt = self.clock.tick(60) / 1000
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.running = False
                elif event.type == pygame.KEYDOWN:
                    self.handle_key(event.key)
            if not self.paused:
                self.accum += dt * SPEEDS[self.speed_index]
                n = int(self.accum)
                self.accum -= n
                self.advance(min(n, 50))
            self.draw()
            pygame.display.flip()
        pygame.quit()

    # ---------- drawing helpers ----------

    def cell_rect(self, row, col):
        return pygame.Rect(self.grid_x + col * self.cell,
                           self.grid_y + row * self.cell, self.cell, self.cell)

    def text(self, s, pos, font=None, colour=INK):
        """Draw text with its top-left at pos. Returns its height."""
        surface = (font or self.font).render(s, True, colour)
        self.screen.blit(surface, pos)
        return surface.get_height()

    def letter(self, s, centre, font, colour):
        surface = font.render(s, True, colour)
        self.screen.blit(surface, surface.get_rect(center=centre))

    # ---------- drawing ----------

    def draw(self):
        self.screen.fill(BG)
        self.draw_queues()
        self.draw_grid()
        self.draw_history()
        self.draw_panel()

    def draw_grid(self):
        cp = self.sim.world.car_park
        for r, row in enumerate(self.sim.grid):
            for c, ch in enumerate(row):
                rect = self.cell_rect(r, c)
                pos = (r, c)
                if ch == "#":
                    pygame.draw.rect(self.screen, WALL, rect)
                elif pos in cp.bays:
                    self.draw_bay(cp.bays[pos], rect)
                else:
                    pygame.draw.rect(self.screen, ROAD, rect)
                    if ch in "EX" and pos not in cp.cars_at:
                        self.letter("IN" if ch == "E" else "OUT", rect.center,
                                    self.font_small, MUTED)
                pygame.draw.rect(self.screen, GRID_LINE, rect, 1)

        for (r, c), car in cp.cars_at.items():
            rect = self.cell_rect(r, c).inflate(-14, -14)
            colour = TYPE_COLOURS[car.type]
            pygame.draw.rect(self.screen, colour, rect, border_radius=8)
            self.letter(TYPE_LETTERS[car.type], rect.center, self.font,
                        label_colour(colour))

    def draw_bay(self, bay, rect):
        bay_colour = TYPE_COLOURS[KIND_TO_TYPE[bay.kind]]
        pygame.draw.rect(self.screen, tint(bay_colour), rect)
        if bay.occupant is not None:
            # the car's own colour inside the bay's colour, so a compact car
            # parked in a standard bay is easy to spot
            car_colour = TYPE_COLOURS[bay.occupant.type]
            inner = rect.inflate(-14, -14)
            pygame.draw.rect(self.screen, car_colour, inner, border_radius=6)
            self.letter(TYPE_LETTERS[bay.occupant.type], inner.center,
                        self.font, label_colour(car_colour))
        else:
            self.letter(TYPE_LETTERS[KIND_TO_TYPE[bay.kind]], rect.center,
                        self.font, shade(bay_colour))
            if bay.reserved_by is not None:
                outline = TYPE_COLOURS[bay.reserved_by.type]
                pygame.draw.rect(self.screen, outline, rect.inflate(-6, -6),
                                 3, border_radius=6)

    def draw_queues(self):
        gate = self.sim.world.gate
        self.draw_queue(f"Entry queue  {len(gate.entry_queue)} / {gate.max_queue}",
                        gate.entry_queue, GRID_X, 18, limit=15)
        self.draw_queue(f"Leaving  {len(gate.exit_queue)}",
                        gate.exit_queue, GRID_X + 456, 18, limit=8)

    def draw_queue(self, label, cars, x, y, limit):
        self.text(label, (x, y), self.font)
        size, gap = 24, 4
        for i, car in enumerate(list(cars)[:limit]):
            rect = pygame.Rect(x + i * (size + gap), y + 26, size, size)
            colour = TYPE_COLOURS[car.type]
            pygame.draw.rect(self.screen, colour, rect, border_radius=5)
            self.letter(TYPE_LETTERS[car.type], rect.center, self.font_small,
                        label_colour(colour))
        if len(cars) > limit:
            self.text(f"+{len(cars) - limit}",
                      (x + limit * (size + gap) + 2, y + 31), self.font_small, MUTED)

    def draw_history(self):
        sim = self.sim
        x0, y0 = GRID_X, self.history_y
        w, h = GRID_W, HISTORY_H
        self.text("Last 400 steps:", (x0, y0 - 22), self.font_small, MUTED)
        self.text("bays occupied", (x0 + 105, y0 - 22), self.font_small, OCCUPANCY_LINE)
        self.text("entry queue", (x0 + 200, y0 - 22), self.font_small, QUEUE_LINE)

        pygame.draw.rect(self.screen, PANEL, (x0, y0, w, h))
        ymax = max(sim.n_bays, sim.world.gate.max_queue) + 2
        # faint line at "all bays full"
        full_y = y0 + h - sim.n_bays / ymax * h
        pygame.draw.line(self.screen, PANEL_LINE, (x0, full_y), (x0 + w, full_y), 1)
        self.text(f"{sim.n_bays} bays", (x0 + w - 52, full_y + 2),
                  self.font_small, MUTED)

        if len(self.history) >= 2:
            step_x = w / HISTORY_LEN
            for index, colour in ((0, OCCUPANCY_LINE), (1, QUEUE_LINE)):
                points = [(x0 + i * step_x, y0 + h - sample[index] / ymax * h)
                          for i, sample in enumerate(self.history)]
                pygame.draw.lines(self.screen, colour, False, points, 2)
        pygame.draw.rect(self.screen, PANEL_LINE, (x0, y0, w, h), 1)

    def draw_panel(self):
        sim = self.sim
        gate = sim.world.gate
        px = self.panel_x
        pygame.draw.rect(self.screen, PANEL, (px, 20, PANEL_W, self.height - 40),
                         border_radius=8)
        pygame.draw.rect(self.screen, PANEL_LINE, (px, 20, PANEL_W, self.height - 40),
                         1, border_radius=8)
        x = px + 16
        y = 34
        y += self.text("Live simulation", (x, y), self.font_big) + 8

        speed = SPEEDS[self.speed_index]
        for line in (f"Strategy   {self.strategy_name}",
                     f"Layout     {self.layout_name}",
                     f"Seed {self.seed}      Step {sim.t}"):
            y += self.text(line, (x, y)) + 4
        if self.paused:
            y += self.text("Speed      PAUSED", (x, y), colour=WARNING) + 4
        else:
            y += self.text(f"Speed      {speed} steps/s", (x, y)) + 4

        y = self.divider(y + 6)
        result = sim.result()
        for line in (f"Bays occupied   {sim.occupancy} / {sim.n_bays}",
                     f"Entry queue     {sim.queue_length} / {gate.max_queue}",
                     f"Admitted        {gate.admitted}",
                     f"Turned away     {gate.turned_away}",
                     f"Avg queue wait  {result['queue_wait']:.1f}"):
            y += self.text(line, (x, y)) + 4

        y = self.divider(y + 6)
        y += self.text("Cars and bays", (x, y), self.font_small, MUTED) + 4
        names = list(TYPE_COLOURS)
        for i, name in enumerate(names):
            colour = TYPE_COLOURS[name]
            cx = x + (i % 2) * 124
            cy = y + (i // 2) * 24
            swatch = pygame.Rect(cx, cy, 18, 18)
            pygame.draw.rect(self.screen, colour, swatch, border_radius=4)
            self.letter(TYPE_LETTERS[name], swatch.center, self.font_small,
                        label_colour(colour))
            self.text(name, (cx + 24, cy + 2), self.font_small)
        y += 52

        y = self.divider(y + 2)
        y += self.text("Controls", (x, y), self.font_small, MUTED) + 4
        for line in ("SPACE   pause / resume",
                     "RIGHT   one step (when paused)",
                     "UP / DOWN   speed",
                     "S   next strategy",
                     "L   next layout",
                     "R   restart     N   new seed",
                     "Q / Esc   quit"):
            y += self.text(line, (x, y), self.font_small) + 3

    def divider(self, y):
        pygame.draw.line(self.screen, PANEL_LINE, (self.panel_x + 16, y),
                         (self.panel_x + PANEL_W - 16, y), 1)
        return y + 10


def main():
    parser = argparse.ArgumentParser(description="Watch the car park simulation.")
    parser.add_argument("--strategy", choices=STRATEGY_NAMES,
                        default="nearest_entrance")
    parser.add_argument("--layout", choices=list(ALL_LAYOUTS), default="baseline")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--speed", type=int, default=10,
                        help=f"steps per second, one of {SPEEDS}")
    args = parser.parse_args()
    Viewer(args.strategy, args.layout, args.seed, args.speed).run()


if __name__ == "__main__":
    main()