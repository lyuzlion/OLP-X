"""Linear programs for choosing a randomized bid in each value cell."""
import numpy as np


def solve_lp(h, reward, gain, target):
    """Maximize expected reward with expected gain at least target.

    h gives value-cell frequencies. Each row of reward and gain lists
    the coefficients for all bids. Return two bids per cell and the
    probability of choosing the first. Use maximum gain if infeasible.
    """
    rows = np.arange(len(h))

    def best(weight):
        k = np.argmax(reward + weight * gain, axis=1)
        return k, float(h @ gain[rows, k])

    lo, hi = 0.0, 1.0
    left, a = best(lo)
    if a >= target:
        return left, left, 1.0
    right, b = best(hi)
    while b < target and hi < 1e12:
        hi *= 4
        right, b = best(hi)
    if b < target:
        k = np.argmax(gain, axis=1)
        return k, k, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        k, c = best(mid)
        if c >= target:
            hi, right, b = mid, k, c
        else:
            lo, left, a = mid, k, c
    return left, right, (b - target) / (b - a)


def budget_policy(h, reward, gain, price, margin, cap):
    """Return conditional bid probabilities for OLP-H, or a zero-bid policy if infeasible."""
    m, n = reward.shape
    rows = np.arange(m)
    mass = h[:, None]
    # A solution with just one constraint is optimal if it satisfies both.
    for coeff, target in ((-np.broadcast_to(price, reward.shape), -cap),
                          (gain, margin)):
        left, right, p = solve_lp(h, reward, coeff, target)
        x = np.zeros_like(reward)
        x[rows, left] = p
        x[rows, right] += 1 - p
        if (np.sum(mass * x * gain) >= margin - 1e-10
                and np.sum(mass * x * price) <= cap + 1e-10):
            return x

    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix

    # Each value cell has its own distribution over bids.
    simplex = csr_matrix((np.ones(m * n), np.arange(m * n), np.arange(m + 1) * n),
                         shape=(m, m * n))
    bounds = csr_matrix(np.stack([(-mass * gain).ravel(), (mass * price).ravel()]))
    result = linprog((-mass * reward).ravel(), A_ub=bounds, b_ub=[-margin, cap],
                     A_eq=simplex, b_eq=np.ones(m), method="highs-ds",
                     options={"primal_feasibility_tolerance": 1e-9,
                              "dual_feasibility_tolerance": 1e-9})
    if result.status == 2:
        x = np.zeros_like(reward)
        x[:, 0] = 1
        return x
    if not result.success:
        raise ArithmeticError(result.message)
    x = np.maximum(result.x.reshape(m, n), 0)
    return x / x.sum(axis=1, keepdims=True)
