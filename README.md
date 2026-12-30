# OLP-X

Online bidding in first-price auctions with a return on investment (ROI)
constraint. Each round, the bidder sees the impression value, submits a bid
and learns only whether it won. A winner pays its own bid.

## Quick start

Use Python 3.9 or later. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python olp.py
```

The default command runs tuned OLP-X on 10,000 synthetic uniform auctions.
Each line reports the method, auction setting, total value, total payment
and ROI violation. Violation is the amount by which payment exceeds value,
or zero when the target is met. The simulator generates all inputs in memory
and prints the results to the terminal.

## Compare bidders

Methods on the same command line see identical values and competing bids.
The seed also controls the randomization of bids.

```sh
python olp.py OLP-X OLP-X-1 --setting atoms --rounds 10000 --seed 17
python olp.py OLP-H --setting uniform --rounds 32768 --budget-rate 0.125
python olp.py OLP-X OLP-C --setting correlated --rounds 10000 --seed 17
```

| Method | What changes | Implementation |
| --- | --- | --- |
| `OLP-X` | Shares win estimates across values and uses tuned parameters | [OLP-X](olpx/olp_x.py) |
| `OLP-X-1` | Uses the theoretical grid sizes, confidence radii and LP slack | [OLP-X](olpx/olp_x.py) |
| `OLP-H` | Plans spending and checks both constraints before submitting a bid | [OLP-H](olpx/olp_h.py) |
| `OLP-C` | Estimates win probabilities separately for each value range | [OLP-C](olpx/olp_c.py) |

The [auction generator](olpx/auctions.py) supports `uniform`, `atoms`, `beta`,
`hard` and `correlated`. The first four draw values and competing bids
independently. In the correlated setting, higher values face weaker competition.
The `hard` setting uses the two-peak construction and requires at least 17 rounds.

The OLP-H command uses uniform auctions to compute a lower bound on the
feasibility margin. The budget rate is the total budget divided by the number
of auctions. It defaults to one sixth. To use a different auction model or
enforce ROI alone, supply the margin bound directly through the Python API.

## Use a bidder online

```python
from olpx import OLPX

bidder = OLPX(rounds=3, seed=17)
for value, competing_bid in [(0.8, 0.4), (0.3, 0.6), (0.7, 0.5)]:
    bid = bidder.bid(value)
    bidder.update(bid >= competing_bid)
print(bidder.totals())
```

Values and bids lie in the unit interval. The comparison in the example
plays the role of the auction platform. In a live integration, pass the
platform's win flag to `update`. Call it once after every bid, including losses.

For OLP-H, `OLPH(rounds, beta0=bound, budget=limit)` takes a positive lower
bound on the feasibility margin and a total spending limit. Omit `budget`
for hard ROI alone. For OLP-C, `OLPC(rounds, lipschitz=bound)` takes an upper
bound on how quickly win probabilities change with value.

## Verification

```sh
python -m unittest discover -s tests -v
```

The [tests](tests/test_bidding.py) check feedback order, tie handling,
estimate sharing, hard constraints after each round, deterministic replay,
lazy updates and the [LP solver](olpx/solver.py). The single-constraint
solver is checked against independent SciPy linear programs.

This repository contains the online algorithms and a small simulator.
The tuned configurations illustrate finite-horizon behavior. The theoretical
regret guarantees do not automatically extend to those configurations.
