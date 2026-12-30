"""OLP-C estimates win probabilities separately within each value cell."""
import math

from .olp_x import OLPX


class OLPC(OLPX):
    """The Lipschitz bound controls how fast win probabilities vary with value."""

    conditional = True

    def __init__(self, rounds, *, lipschitz=3.0, seed=None, delta=0.05):
        if rounds < 1:
            raise ValueError("Expected positive rounds.")
        if not math.isfinite(lipschitz) or lipschitz < 0:
            raise ValueError("Expected a finite, nonnegative Lipschitz bound.")
        self.lipschitz = lipschitz
        k = math.ceil((rounds / (1 + lipschitz)) ** 0.25)
        m = math.ceil((1 + lipschitz) * k)
        self.radius_scale = self.slack_scale = 0.2
        self._initialize(rounds, k, m, seed, delta)
