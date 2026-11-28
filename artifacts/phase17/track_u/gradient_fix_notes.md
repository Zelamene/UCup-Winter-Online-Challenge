# Track U gradient investigation — straight-through bug and re-pilot plan

## Status

The old step-500 KILL remains the historical result, but it is **superseded for decision-making**: that run trained with a wrong gradient. No new U candidate has been submitted, and the re-pilot has not yet been run.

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

## Next step

Bounded re-pilot on case 4 only, decide by Mon 30 Nov:

1. train about 3 h with the fixed gradient, `soft_wall=0.15`, and LR `1e-3`;
2. keep the best checkpoint by held-out BER;
3. gate with the unchanged U3 rule (`+2,000` on seeds `2024` and `31337`, positive on `6060`);
4. only if case 4 passes, repeat for case 10.

No v21 submission should be made from Track U until that gate passes and a full final gate is green.
