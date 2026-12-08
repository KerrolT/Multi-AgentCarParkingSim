from simulation import compare, run_simulation
from strategies import STRATEGIES


def main():
    compare(STRATEGIES, seeds=range(100))

    # To watch a single run instead, uncomment:
    # run_simulation(STRATEGIES["nearest_entrance"], seed=42, verbose=True)


if __name__ == "__main__":
    main()