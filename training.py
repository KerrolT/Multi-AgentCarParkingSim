"""Pre-training for the learning strategies.

Without it, a learner starts every run knowing nothing, so its metrics mix
the cost of learning with how good the learned policy is. Here a learner is
first trained on a series of separate runs (training seeds that never
overlap the test seeds), then tested in one of two modes:

  warm    pre-trained, and keeps learning (and exploring) during the test
  frozen  pre-trained, then acts greedily with no further updates

"cold" is the original behaviour: a fresh learner every run.
"""
import copy

from simulation import run_simulation
from strategies import STRATEGIES

# Training seeds start far above the test seeds (0-99), so a learner is
# never tested on a run it trained on.
TRAIN_SEED_BASE = 1_000_000


def training_seeds(test_seed, episodes):
    """The training seeds used for one test seed. Every learner tested on a
    seed trains on the same runs, so learners stay paired."""
    start = TRAIN_SEED_BASE + test_seed * 1000
    return range(start, start + episodes)


def pretrain(name, layout, seeds, arrival_rate, steps=500, strategy_seed=0):
    """Trains one learner on a run per seed, in order.

    Returns (strategy, curve): curve holds the metrics of each training run,
    so curve[i] shows how good the learner was during episode i.
    """
    strategy = STRATEGIES[name](strategy_seed)
    curve = []
    for seed in seeds:
        curve.append(run_simulation(None, seed, layout=layout, steps=steps,
                                    arrival_rate=arrival_rate,
                                    strategy=strategy))
    return strategy, curve


def evaluate_modes(name, layout, test_seed, episodes, arrival_rate, steps=500):
    """Tests one learner on one test seed in all three modes.

    Returns (rows, curve): one result row per mode, and the training curve.
    The warm and frozen copies come from the same training, so the only
    difference between them is what happens during the test.
    """
    kwargs = dict(layout=layout, steps=steps, arrival_rate=arrival_rate)
    rows = {"cold": run_simulation(STRATEGIES[name], test_seed, **kwargs)}

    trained, curve = pretrain(name, layout,
                              training_seeds(test_seed, episodes),
                              arrival_rate, steps,
                              strategy_seed=test_seed + 10_000)
    warm = copy.deepcopy(trained)
    rows["warm"] = run_simulation(None, test_seed, strategy=warm, **kwargs)
    frozen = copy.deepcopy(trained)
    frozen.freeze()
    rows["frozen"] = run_simulation(None, test_seed, strategy=frozen, **kwargs)
    return rows, curve
