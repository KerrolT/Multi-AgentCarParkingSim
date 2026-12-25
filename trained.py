"""Trained drivers to watch in the viewer.

Training takes minutes, so it is done once and what the drivers learned is
kept in trained_drivers.json. These are pool 0 of the experiments: the same
seeds, settings and number of training runs as in train_drivers.py. One pool
is an example, not a result: results are averages over 30 pools.

  python trained.py          train them again (needs numba)
"""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from drivers import LARGE_POOL, REWARDS, DriverPool
from environment import ALL_LAYOUTS, LARGE

FILE = Path(__file__).with_name("trained_drivers.json")
POOL_SEED = 10_000                                  # pool 0 in train_drivers.py
NAMES = {f"drivers_{reward}": reward for reward in REWARDS}


def settings(layout):
    return LARGE_POOL if layout == LARGE["layout"] else {}


def load_pool(name, layout):
    """A frozen DriverPool that knows what the trained drivers learned."""
    saved = json.loads(FILE.read_text())[layout][NAMES[name]]
    pool = DriverPool(POOL_SEED, NAMES[name], **settings(layout))
    for driver, weights in zip(pool.drivers, saved["weights"], strict=True):
        driver.weights = weights
    pool.freeze()
    pool.episode = saved["episodes"]      # random draws carry on from training
    return pool


def _train(layout):
    from fastpool import FastPool
    from train_drivers import EPISODES, LARGE_EPISODES, RATE
    from training import training_seeds

    kw, episodes = dict(arrival_rate=RATE), EPISODES
    if layout == LARGE["layout"]:
        kw = {k: v for k, v in LARGE.items() if k != "layout"}
        episodes = LARGE_EPISODES
    pools = {r: FastPool(POOL_SEED, r, layout=layout, **settings(layout))
             for r in REWARDS}
    for seed in training_seeds(0, episodes):
        for pool in pools.values():
            pool.run(seed, **kw)
    return layout, {r: {"episodes": episodes, "weights": pool.W.tolist()}
                    for r, pool in pools.items()}


def main():
    with ProcessPoolExecutor() as workers:
        trained = dict(workers.map(_train, ALL_LAYOUTS))
    FILE.write_text(json.dumps(trained))
    print("Saved", FILE.name)


if __name__ == "__main__":
    main()
