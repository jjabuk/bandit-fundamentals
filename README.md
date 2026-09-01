# bandit-fundamentals

Multi-armed bandits built from scratch, one mechanism at a time.

## The problem

One product, five price points as arms (€10 to €18). Conversion is
Bernoulli and falls with price, but not fast enough near the low end for
the highest-converting price to also be the most profitable one — raising
price from €10 to €12 costs almost no conversions yet, so it wins on
revenue anyway. The best arm is not the one that converts most often.

Revenue (`price` × `conversion`) is the quantity that matters, and it's what
regret is measured against — not conversion on its own.

<p align="center">
  <img src="figures/conversion_curve.svg" width="70%" alt="Conversion curve for the pricing bandit">
</p>

## What's here so far: the environment, the harness, and two reference policies

### `environment.py`

The toy problem. Fixed price points, a logistic conversion curve, a `PricingBandit` that returns a Bernoulli conversion outcome (and the revenue it produced) per pull. Parameters are chosen once and not touched again.

### `regret.py`

Regret against the _true_ optimum, not against the realised payout. A policy that gets lucky on a bad arm's draw still paid for picking the bad arm; scoring against what happened instead of what was possible would let noise cancel out mistakes.

### `runner.py`

Replications. A single trajectory is one draw from a noisy process; the shape that actually matters — linear versus sublinear regret — only shows up once it's averaged over many seeds.

### `policies/random_policy.py`, `policies/oracle.py`

The floor and the ceiling, not real policies — they exist to prove the harness itself is trustworthy before any real policy is judged against it. The oracle's regret is identically zero, the random policy's regret grows linearly in T. If either of those stops being true, the bug is in the harness, not in whichever real policy is being tested against it.

<p align="center">
  <img src="figures/trajectories.svg" width="90%" alt="Bubble chart of random and oracle policy trajectories">
</p>

Same two policies, seen instead of measured: 120 pulls each, bubble size is the revenue a pull earned (0 draws as a miss, marked ×). Random scatters across all five prices with no memory of what happened last time. Oracle never leaves €12 — every point is jittered slightly so 120 pulls at one price don't stack into an unreadable solid bar, but the row itself never moves.

<p align="center">
  <img src="figures/random_evolution.svg" width="46%" alt="Random policy: price, revenue and cumulative regret over 120 trials">
  <img src="figures/oracle_evolution.svg" width="46%" alt="Oracle policy: price, revenue and cumulative regret over 120 trials">
</p>

The same 120 trials again, this time one policy per figure, three panels stacked on a shared axis: what it chose, what that pull earned, and what it has cost so far against the true optimum. Both regret panels share the same 0-to-worst-case scale, so oracle's flat line sitting at the bottom of the axis and random's ramp climbing toward the top is the comparison, even though they're two separate files.

## Not here yet

Epsilon-greedy, UCB1 and Thompson sampling, and the tests that pin down
their specific correctness properties: `epsilon=1` has to reduce to the
random policy; a Thompson sampling posterior has to match
`Beta(1+successes, 1+failures)` exactly, because that's arithmetic, not
estimation.

## Running

```
uv sync
```

The hero figure is the one piece not in Python. Python computes the
environment's numbers and hands them to R as a CSV — same seam as the
Python/R split elsewhere in the portfolio, no `reticulate`:

```
uv run python scripts/export_environment.py
Rscript r/plot_conversion_curve.R

uv run python scripts/export_trajectories.py
Rscript r/plot_trajectories.R
Rscript r/plot_evolution.R
```

Needs R with `ggplot2`, `scales`, and `svglite`. `r/common.R` carries the
plot theme (`my_theme()`).
