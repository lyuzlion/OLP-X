"""Run one or more bidders on matched synthetic first-price auctions."""
import argparse

import numpy as np

from olpx import OLPC, OLPH, OLPX
from olpx.auctions import SETTINGS, draw, simulate


METHODS = ("OLP-X", "OLP-X-1", "OLP-H", "OLP-C")


def run(method="OLP-X", rounds=10000, seed=17, *, setting=None, budget_rate=None):
    """Run a bidder on a fresh sequence. Reusing the seed matches auction draws."""
    if rounds < 1 or method not in METHODS:
        raise ValueError("Choose a supported method and a positive number of rounds.")
    if budget_rate is not None and method != "OLP-H":
        raise ValueError("Only OLP-H supports a hard budget.")
    if setting is None:
        setting = "correlated" if method == "OLP-C" else "uniform"
    rng = np.random.default_rng(seed)
    values, competing = draw(setting, rounds, rng)
    if method == "OLP-H":
        if setting != "uniform":
            raise ValueError("The built-in OLP-H margin is for uniform auctions only.")
        rate = 1 / 6 if budget_rate is None else budget_rate
        if not 0 < rate <= 1:
            raise ValueError("The budget rate must be in (0, 1].")
        # Uniform auctions admit this common ROI and budget margin.
        margin = rate - 3 * rate**2 if rate < 1 / 6 else 1 / 12
        bidder = OLPH(rounds, beta0=margin / 2, budget=rate * rounds, seed=rng)
    elif method == "OLP-C":
        bidder = OLPC(rounds, seed=rng)
    else:
        bidder = OLPX(rounds, theory=method == "OLP-X-1", seed=rng)
    return simulate(bidder, values, competing)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("methods", nargs="*", metavar="METHOD",
                        help="One or more of " + ", ".join(METHODS))
    parser.add_argument("--setting", choices=SETTINGS)
    parser.add_argument("--rounds", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--budget-rate", type=float, help="Budget per round for OLP-H")
    args = parser.parse_args()
    methods = args.methods or ["OLP-X"]
    if args.budget_rate is not None and "OLP-H" not in methods:
        parser.error("--budget-rate requires OLP-H")
    setting = args.setting or ("correlated" if "OLP-C" in methods else "uniform")
    if "OLP-H" in methods and setting != "uniform":
        parser.error("Choose --setting uniform for OLP-H.")
    if any(method not in METHODS for method in methods):
        parser.error("Available methods: " + ", ".join(METHODS))
    for method in methods:
        rate = args.budget_rate if method == "OLP-H" else None
        try:
            totals = run(method, args.rounds, args.seed, setting=setting, budget_rate=rate)
        except ValueError as exc:
            parser.error(str(exc))
        print(method, setting, totals)


if __name__ == "__main__":
    main()
