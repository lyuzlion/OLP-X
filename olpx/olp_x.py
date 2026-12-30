"""OLP-X with lazy updates and shared estimates across impression values."""
import math

import numpy as np

from .solver import solve_lp


def grid_size(rounds, scale=1.0):
    """Avoid rounding an exact cube root up to the next integer."""
    if rounds < 1:
        raise ValueError("Expected positive rounds.")
    return math.ceil(scale * rounds ** (1 / 3) - 1e-9)


class OLPX:
    """Call bid(value) and then update(won) exactly once per auction."""

    conditional = False
    lipschitz = 0.0

    def __init__(self, rounds, *, theory=False, seed=None, delta=0.05):
        if theory:
            k = m = grid_size(rounds)
            self.radius_scale = self.slack_scale = 1.0
        else:
            k = max(2, grid_size(rounds, 0.6))
            m = max(2, grid_size(rounds, 3.0))
            self.radius_scale, self.slack_scale = 0.23, 0.0
        self._initialize(rounds, k, m, seed, delta)

    def _initialize(self, rounds, k, m, seed, delta):
        if rounds < 1 or not 0 < delta < 1:
            raise ValueError("Expected positive rounds and delta in (0, 1).")
        self.rounds = rounds
        self.rng = np.random.default_rng(seed)
        self.grid = np.arange(k + 1) / k
        self.cells = np.arange(m)[:, None] / m
        self.hist = np.zeros(m)
        self.iota = math.log(8 * (k + 1) * m * rounds / delta)
        self.log_hist = m * math.log(2) + math.log(8 * rounds / delta)
        self.counts = np.zeros((m if self.conditional else 1, k + 1), dtype=np.int64)
        self.wins = np.zeros_like(self.counts)
        self.t = self.solves = self._next_fit = 0
        self.payment = self.credit = 0.0
        self._pending = None

    def _bounds(self):
        """Enforce monotonicity in bid, separately for each row of counts."""
        n = np.maximum(self.counts, 1)
        mean = self.wins / n
        radius = self.radius_scale * np.sqrt(self.iota / (2 * n))
        radius = np.where(self.counts > 0, radius, 1.0)
        upper = np.minimum(1.0, mean + radius)
        lower = np.maximum(0.0, mean - radius)
        upper = np.minimum.accumulate(upper[:, ::-1], axis=1)[:, ::-1]
        lower = np.maximum.accumulate(lower, axis=1)
        return upper, lower

    def _refresh(self):
        upper, lower = self._bounds()
        diff = self.cells - self.grid
        reward = self.cells * upper
        # A lower win probability is optimistic when a win would cost credit.
        gain = np.where(diff >= 0, diff * upper, diff * lower)
        m = len(self.hist)
        h = self.hist / self.t if self.t else np.full(m, 1 / m)
        eps = min(2.0, math.sqrt(2 * self.log_hist / max(self.t, 1)))
        self._plan(h, reward, gain, lower, eps)
        self.solves += 1
        self._next_fit = max(1, 2 * self.t)
        self._trigger = np.maximum(1, 2 * self.counts)

    def _plan(self, h, reward, gain, lower, eps):
        k, m = len(self.grid) - 1, len(h)
        slack = self.slack_scale * (1 / k + (1 + self.lipschitz) / m + 2 * eps)
        self._policy = solve_lp(h, reward, gain, -slack)

    def _choose(self, cell, value, coin):
        left, right, p = self._policy
        return left[cell] if coin < p else right[cell]

    def bid(self, value):
        """Submit a bid using the current value and past feedback only."""
        if self._pending is not None:
            raise RuntimeError("Call update(won) before the next bid.")
        if self.t >= self.rounds:
            raise RuntimeError("The auction sequence is complete.")
        if not 0 <= value <= 1:
            raise ValueError("Expected a value in [0, 1].")
        if self.t >= self._next_fit:
            self._refresh()
        m = len(self.hist)
        cell = min(int(value * m), m - 1)
        k = self._choose(cell, value, self.rng.random())
        self._pending = (cell, k, float(value))
        return float(self.grid[k])

    def update(self, won):
        """Observe one bit of feedback. Only a win incurs payment."""
        if self._pending is None:
            raise RuntimeError("Call bid(value) before update(won).")
        if won not in (False, True):
            raise ValueError("Expected binary feedback.")
        cell, k, value = self._pending
        row = cell if self.conditional else 0
        if won:
            self.payment += float(self.grid[k])
            self.credit += value - float(self.grid[k])
            self.wins[row, k] += 1
        self.counts[row, k] += 1
        self.hist[cell] += 1
        self.t += 1
        # Refit after a first observation or a doubling since the last LP.
        if self.counts[row, k] >= self._trigger[row, k]:
            self._next_fit = self.t
        self._pending = None

    def totals(self):
        """Credit is cumulative value minus cumulative payment."""
        return dict(value=self.payment + self.credit, payment=self.payment,
                    roi_violation=max(0.0, -self.credit))
