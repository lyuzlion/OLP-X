"""OLP-H plans with a safety margin and checks each bid before submission."""
import math

import numpy as np

from .olp_x import OLPX, grid_size
from .solver import budget_policy, solve_lp


class OLPH(OLPX):
    """beta0 is a positive lower bound on the feasibility margin.
    Set budget to the total spending limit, or omit it for hard ROI only.
    """

    def __init__(self, rounds, *, beta0, budget=None, seed=None, delta=0.05):
        if not math.isfinite(beta0) or beta0 <= 0:
            raise ValueError("Expected a positive feasibility margin bound.")
        if budget is not None and (not math.isfinite(budget) or budget <= 0):
            raise ValueError("Expected a positive budget.")
        self.beta0, self.budget = beta0, budget
        self.radius_scale = 0.2
        self.roi_blocks = self.budget_blocks = 0
        k = grid_size(rounds)
        self._initialize(rounds, k, k, seed, delta)

    def _plan(self, h, reward, gain, lower, eps):
        k = len(self.grid) - 1
        radius = math.sqrt(k * self.iota / max(self.t, 1))
        margin = min(self.beta0 / 4, 0.2 * (radius + eps))
        if self.budget is None:
            left, right, p = solve_lp(h, reward, gain, margin)
            rows = np.arange(len(h))
            credit = h @ (p * gain[rows, left] + (1 - p) * gain[rows, right])
            if credit < margin - 1e-9:
                left = right = np.zeros(len(h), dtype=int)
            self._policy = left, right, p
        else:
            cap = self.budget / self.rounds - margin
            policy = budget_policy(h, reward, gain, self.grid * lower, margin, cap)
            self._cdf = policy.cumsum(axis=1)
            self._cdf[:, -1] = 1.0

    def _choose(self, cell, value, coin):
        if self.budget is None:
            k = super()._choose(cell, value, coin)
        else:
            k = np.searchsorted(self._cdf[cell], coin, side="right")
        bid = float(self.grid[k])
        # Check the consequences of winning before receiving any feedback.
        block_roi = self.credit < bid - value
        block_budget = self.budget is not None and self.payment + bid > self.budget
        self.roi_blocks += int(block_roi)
        self.budget_blocks += int(block_budget)
        return 0 if block_roi or block_budget else k
