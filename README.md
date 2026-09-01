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

## What's here so far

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

### `policies/epsilon_greedy.py`

The first real policy — explores with probability epsilon, otherwise plays the best mean seen so far. `tests/test_epsilon_greedy.py` pins down the two edges where it collapses into something else: `epsilon=1` has to match the random policy's regret within noise, `epsilon=0` has to lock onto whichever arm it happens to pull first and never leave, whatever that pull returned.

#### One run: what each schedule actually does

<p align="center">
  <img src="figures/epsilon_comparison.svg" width="95%" alt="Epsilon-greedy at three constant exploration rates plus a decaying schedule: price, revenue and cumulative regret over 120 trials">
</p>

Four schedules, not one rate charted next to the boundary cases the tests use — `epsilon=0` and `epsilon=1` are edges chosen to be provable, not settings anyone would run. `epsilon=0.1`, `0.5`, `0.9` and decaying `epsilon=1/t` are all real choices, same seed across all four so the differences here are the schedule, not luck.

**0.1 locks onto €10** — the highest-converting arm, not the most profitable one — within the first handful of trials, and ten percent exploration over 120 trials never digs it back out (final regret ≈200).

**0.9 explores well** but pays for it almost every single trial (final regret ≈238).

**0.5 lands in between** (≈161).

**`1/t` settles on €12** — the actual best arm — by trial 15 and finishes at ≈7, far ahead of the other three.

Tempting conclusion: 0.5 beats 0.1, and `1/t` beats everything. The next chart shows why that conclusion doesn't survive a different seed.

#### Two hundred runs: how much the one above was luck

<p align="center">
  <img src="figures/epsilon_bands.svg" width="90%" alt="Mean regret with 10th-90th percentile bands for four epsilon schedules, 200 replications each">
</p>

Averaged over 200 runs, the single-run ranking above partly reverses: **`epsilon=0.1`'s mean (≈108) is essentially tied with `1/t`'s (≈103)** — both clearly ahead of 0.5 (≈160) and 0.9 (≈245).

`epsilon=0.9`'s band is the narrowest of the four — consistently mediocre, no surprises.

`1/t`'s band is the widest by far: the same 200 runs that give it the best mean also include its single worst outcome, regret ≈792 — more than double the worst outcome any constant rate produced (≈340, at `epsilon=0.1`). The mean looks best; the tail is the worst. That is the whole trade-off `epsilon` makes.

### `policies/ucb1.py`

Confidence-bound exploration instead of a coin flip: every arm is forced once, then each pull goes to `argmax(mean + c * sqrt(2 ln t / n))` — the arm with the best evidence or the least of it. `tests/test_ucb1.py` pins down two traps: rewards have to be normalised into `[0,1]` before the bound means anything, and the bonus has to be able to override a higher mean when an arm barely has any pulls — a plain "pick the best mean" policy would fail that second test outright.

#### One run: what each exploration constant actually does

<p align="center">
  <img src="figures/ucb1_comparison.svg" width="85%" alt="UCB1 at three exploration constants: price, revenue and cumulative regret over 120 trials">
</p>

`c=1.0` is the textbook bound (Auer et al., 2002) — the constant a proof of `O(log T)` regret actually requires.

`c=0.1` settles on €12 by trial 30 and stays there, final regret ≈52.

`c=1.0` is still actively sampling all five prices past trial 100, final regret ≈202.

`c=4.0` never stops exploring broadly, final regret ≈240.

#### After 200 runs

<p align="center">
  <img src="figures/ucb1_bands.svg" width="85%" alt="Mean regret with 10th-90th percentile bands for three UCB1 exploration constants, 200 replications each">
</p>

Averaged over 200 runs the ranking from the single run holds — `c=0.1` (mean ≈68) clearly beats `c=1.0` (≈174), which beats `c=4.0` (≈235). Unlike epsilon-greedy, nothing here reverses.

`c=0.1`'s band is by far the widest (its 200 outcomes range from 11 to 330), `c=4.0`'s is the narrowest (218 to 260). The proven bound isn't proven to be the best mean at T=120 — it's proven to keep the regret from ever growing faster than `log T`, at every horizon. A smaller `c` is a bet that the horizon stays short enough that the guarantee never gets tested.

#### Sweeping the exploration constant

<p align="center">
  <img src="figures/ucb1_sweep.svg" width="90%" alt="UCB1 final regret at T=120 across 15 exploration constants from 0.1 to 10, 200 replications each, mean with 10th-90th percentile and min-max bands">
</p>

15 values of `c`, log-spaced from 0.1 to 10, 200 replications each, final-trial regret only.

The mean-minimising `c` isn't at the edge of what was swept — it sits around `c≈0.14` (mean ≈66), barely below `c=0.1`'s own ≈68, then rises smoothly and monotonically as `c` grows, flattening out past `c≈5`. The min-max band (outer, faint) tells the sharper story: at `c=0.1` a single run could land anywhere from 11 to 330 — a 30x spread — while by `c=10` every one of 200 runs falls between 243 and 264. Turning `c` down doesn't just lower the average; it trades a narrow, predictable outcome for a wide, unpredictable one, continuously, not as a jump between three settings.

## Not here yet

Thompson sampling, and the test that pins down its correctness property:
a posterior has to match `Beta(1+successes, 1+failures)` exactly, because
that's arithmetic, not estimation.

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

uv run python scripts/export_epsilon_bands.py
Rscript r/plot_epsilon_bands.R

uv run python scripts/export_ucb1_bands.py
Rscript r/plot_ucb1_bands.R

uv run python scripts/export_ucb1_sweep.py
Rscript r/plot_ucb1_sweep.R
```

Needs R with `ggplot2`, `scales`, and `svglite`. `r/common.R` carries the
plot theme (`my_theme()`).
