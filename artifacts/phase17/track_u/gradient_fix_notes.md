# Track U gradient investigation — straight-through bug and re-pilot plan

## Status

The old step-500 KILL was superseded for one bounded re-pilot, which has now completed and **failed U3 on all three seeds**. Track U remains excluded from v21. No U candidate has been submitted.

## Symptom

The user-reported training loss rose under Adam instead of falling:

| Minibatch | 25 | 50 | 75 | 325–375 |
|---|---:|---:|---:|---:|
| Training loss | `0.142` | `0.163` | `0.200` | `0.21–0.24` |

Held-out errors jumped (`12.5k → 18.5k → 12.9k → 20.0k`) instead of settling. A rising optimiser-objective is evidence of a wrong gradient, not a capacity ceiling.

## Root cause

`tools/unfold_kspin_torch.py` used a straight-through clamp:

```python
x = x_hard.detach() + (x_new - x_new.detach())
y = y_new.masked_fill(clipped, 0.0)
```

About 87% of spins are on a wall. Their backward pass pretended `x` kept moving past `±1` while the forward pass pinned it and reset `y`. Over 50 steps the gradient described an unclamped bSB system, not the decoder being run. The forward pass itself was already bit-identical to `kspin_reference`.

## Fix

The exact hard path now uses the clamp's true derivative:

```python
x = torch.where(clipped, sign, x_new)
y = y_new.masked_fill(clipped, 0.0)
```

Clamped steps contribute zero gradient; unsaturated steps keep identity. Gradients still flow through spins that leave the wall and through all pre-wall parameters.

## Additional finding: hard walls are still numerically nonsmooth

The mandated sanity check (20 small SGD steps plus five finite-difference directions) was added to `tools/train_unfold_kspin.py` and made mandatory before training. On the exact hard-clamped forward it still fails:

- `gradient_sanity_hard_wall.json`: `monotonic=false`, `min_cosine=-1.0`.

Even tiny parameter changes flip wall conditions across the 50-step recurrence, so both SGD monotonicity and finite differences are ill-posed on the hard path. This is separate from the straight-through bug.

Per the user's backup plan, training now uses a smooth clamp/reset with width `soft_wall=0.15` while acceptance continues to use the exact hard decoder via `decode_exact`. The smooth gate is:

```python
gate = sigmoid((abs(x_new) - 1.0) / soft_wall)
x = (1 - gate) * x_new + gate * sign
y = y_new * (1 - gate)
```

Default training LR was lowered from `3e-3` to `1e-3`. The gradient check uses its own deliberately tiny SGD LR (`3e-7`) so it tests the local derivative rather than large-step stability.

- `gradient_sanity_soft_wall.json`: `monotonic=true`, `min_cosine=1.0`, passed.

## Permanent regression proof

- `tools/tests/test_unfold_gradient.py` asserts monotonic descent over 20 SGD steps and finite-difference cosine above `0.9` on five directions.
- `tools/tests/test_unfold_equivalence.py` still confirms the exact hard path is bit-identical to `kspin_reference` on cases 4 and 10.
- Focused run: both tests pass in `319.733 s`.

## Bounded case-4 re-pilot outcome

Ran 500 minibatches with the fixed gradient, `soft_wall=0.15`, LR `1e-3`, batch 128, in `3,989 s`. Evidence: `repilot/train.log` and `repilot/unfold_N1296.json`.

- Step 0 exactly matched the v19 cache: `11,193` errors.
- Best held-out checkpoint was step 50 at `10,897` errors (`BER 0.033632716`), a `296`-error improvement on held-out seed 4242.
- No later checkpoint beat that; after kappa switched to 8 at step 275, held-out errors stayed around `11.4k–11.8k`.
- Training loss remained noisy (`0.126–0.240`), but unlike the killed run it did not show the same sustained early rise.

U3 gate evidence: `repilot/u3_gate.json`.

| Seed | Role | v19 errors | Candidate errors | Gain | 95% CI | Gate |
|---:|:---|---:|---:|---:|:---|:---|
| 2024 | required | 21,732 | 22,018 | `-567.82` | `[-2,071.82,+865.97]` | FAIL |
| 31337 | required | 21,407 | 21,429 | `-44.61` | `[-1,564.29,+1,583.73]` | FAIL |
| 6060 | fresh | 21,293 | 21,643 | `-708.06` | `[-2,440.67,+912.62]` | FAIL |

## Decision

**Track U is killed again and remains excluded from v21.** The gradient fix removed the catastrophic regression, but the held-out improvement did not generalise to the gate seeds, and no seed showed a positive gain. Do not run case 10 U after case 4 failed.

Likely contributors: overfitting to held-out seed 4242, soft-wall/exact-decoder mismatch, and noisy late training after the kappa switch. This is a genuinely negative re-pilot result, not the old gradient artifact.

Next work is the non-U plan: case 10 up to six trajectories, then case 7 from the T2-tuned single trajectory. No v21 submission should be made unless a full final gate passes.
