"""Synthetic first-price auctions. Competing bids stay inside the simulator."""
import numpy as np


SETTINGS = ("uniform", "atoms", "beta", "hard", "correlated")


def _two_peak_bids(rng, rounds):
    """Invert the competing-bid CDF of the middle two-peak instance."""
    gamma = 0.02 * rounds ** (-1 / 3)
    width = 8 * gamma
    slots = int(1 / (128 * gamma))
    if not slots:
        raise ValueError("The hard setting needs at least 17 auctions.")
    offset = (2 * ((slots + 1) // 2) - 1) * width
    grid = np.linspace(0, 1, 400001)
    peaks = sum(np.maximum(0, 1 - np.abs(grid - (base + offset)) / width)
                for base in (0.25, 0.5))
    middle = (1 / 8 + gamma * peaks) / np.maximum(1 - grid, 1e-12)
    cdf = np.where(grid < 0.25, 2 / 3 * grid, np.where(grid < 7 / 8, middle, 1.0))
    return np.interp(rng.random(rounds), np.minimum(cdf, 1.0), grid)


def draw(setting, rounds, rng):
    """Generate impression values and highest competing bids."""
    if setting == "hard":
        return np.full(rounds, 0.5), _two_peak_bids(rng, rounds)
    if setting == "beta":
        return rng.beta(2, 2, rounds), rng.beta(5, 2, rounds)
    values = rng.random(rounds)
    draws = rng.random(rounds)
    if setting == "uniform":
        return values, draws
    if setting == "atoms":
        bids = np.where(draws < 0.3, 0.31, rng.random(rounds))
        return values, np.where((draws >= 0.3) & (draws < 0.6), 0.57, bids)
    if setting == "correlated":
        shift = 0.6 * (1 - (3 * values**2 - 2 * values**3))
        return values, shift + 0.3 * draws
    raise ValueError(f"Unknown setting: {setting}")


def simulate(bidder, values, competing):
    """Replay a sequence without passing any competing bid to the bidder."""
    if len(values) != len(competing) or len(values) != bidder.rounds - bidder.t:
        raise ValueError("Supply one value and competing bid per remaining round.")
    for value, threshold in zip(values, competing):
        bid = bidder.bid(value)
        bidder.update(bid >= threshold)
    return bidder.totals()
