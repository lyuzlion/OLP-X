"""Checks for the online interface, auction feedback and LP policies."""
import unittest

import numpy as np
from scipy.optimize import linprog

from olp import run
from olpx import OLPC, OLPH, OLPX
from olpx.auctions import SETTINGS, draw, simulate
from olpx.solver import budget_policy, solve_lp


class BiddingTests(unittest.TestCase):
    def test_feedback_order(self):
        bidder = OLPX(1, seed=5)
        with self.assertRaises(RuntimeError):
            bidder.update(True)
        with self.assertRaises(ValueError):
            bidder.bid(1.1)
        bid = bidder.bid(1.0)
        with self.assertRaises(RuntimeError):
            bidder.bid(0.5)
        bidder.update(True)
        self.assertAlmostEqual(bidder.totals()["value"], 1.0)
        self.assertEqual(bidder.payment, bid)
        with self.assertRaises(RuntimeError):
            bidder.bid(0.0)

    def test_ties_win_and_losses_cost_nothing(self):
        bidder = OLPX(2, seed=1)
        first = bidder.bid(0.7)
        bidder.update(False)
        self.assertEqual(bidder.payment, 0)
        self.assertEqual(bidder.wins.sum(), 0)
        self.assertTrue(0 <= first <= 1)
        # Replay a tie at the exact next bid of an identical bidder.
        twin = OLPX(2, seed=1)
        twin.bid(0.7)
        twin.update(False)
        threshold = twin.bid(0.4)
        result = simulate(bidder, [0.4], [threshold])
        self.assertAlmostEqual(result["value"], 0.4)
        self.assertEqual(bidder.wins.sum(), 1)

    def test_estimate_sharing(self):
        for bidder, rows in [(OLPX(64), 1), (OLPC(64), 2)]:
            for value in (0.0, 1.0):
                bidder.bid(value)
                bidder.update(True)
            self.assertEqual(np.count_nonzero(bidder.counts.sum(axis=1)), rows)
            self.assertEqual(bidder.counts.sum(), 2)
            self.assertEqual(bidder.hist.sum(), 2)

    def test_hard_constraints_after_every_round(self):
        values, competing = draw("uniform", 2048, np.random.default_rng(9))
        for budget in (None, 128.0):
            bidder = OLPH(len(values), beta0=0.01, budget=budget, seed=2)
            for value, threshold in zip(values, competing):
                bid = bidder.bid(value)
                self.assertGreaterEqual(bidder.credit + value - bid, -1e-12)
                if budget is not None:
                    self.assertLessEqual(bidder.payment + bid, budget)
                bidder.update(bid >= threshold)
                self.assertGreaterEqual(bidder.credit, -1e-12)
            self.assertGreater(bidder.payment, 0)

    def test_seeded_auctions(self):
        for setting in SETTINGS:
            with self.subTest(setting=setting):
                a = run(rounds=125, seed=7, setting=setting)
                b = run(rounds=125, seed=7, setting=setting)
                self.assertEqual(a, b)
                self.assertAlmostEqual(a["roi_violation"], max(0, a["payment"] - a["value"]))

    def test_lazy_updates(self):
        bidder = OLPX(1000, seed=4)
        simulate(bidder, *draw("uniform", 1000, np.random.default_rng(8)))
        self.assertLess(bidder.solves, bidder.t)
        self.assertEqual(bidder.counts.sum(), bidder.t)
        self.assertEqual(bidder.hist.sum(), bidder.t)


class SolverTests(unittest.TestCase):
    def test_single_constraint_against_direct_lp(self):
        rng = np.random.default_rng(11)
        h = np.array([0.25, 0.75])
        rows = np.arange(len(h))
        for _ in range(10):
            reward = rng.random((2, 4))
            gain = rng.uniform(-1, 1, size=(2, 4))
            gain[:, 0] = 0
            left, right, p = solve_lp(h, reward, gain, 0)
            x = np.zeros_like(reward)
            x[rows, left] = p
            x[rows, right] += 1 - p
            mass = h[:, None]
            ref = linprog(-(mass * reward).ravel(), A_ub=[-(mass * gain).ravel()],
                          b_ub=[0], A_eq=np.kron(np.eye(2), np.ones(4)), b_eq=np.ones(2))
            self.assertTrue(ref.success)
            self.assertGreaterEqual(np.sum(mass * x * gain), -1e-10)
            self.assertAlmostEqual(np.sum(mass * x * reward), -ref.fun)

    def test_joint_constraints_and_infeasible_fallback(self):
        h = np.array([1.0])
        # The highest reward per dollar has negative gain. Both bounds bind.
        reward = np.array([[0.0, 0.25, 1.0]])
        gain = np.array([[0.0, 0.25, -0.25]])
        price = np.array([0.0, 0.25, 0.75])
        policy = budget_policy(h, reward, gain, price, 0.05, 0.25)
        np.testing.assert_allclose(policy, [[0.4, 0.4, 0.2]])
        fallback = budget_policy(h, reward, gain, price, 0.5, 0.25)
        np.testing.assert_array_equal(fallback, [[1, 0, 0]])
