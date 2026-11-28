# Case 10 T4 result — no six-trajectory gain

T4 started from the accepted v20 two-trajectory case-10 portfolio and tried all
126 T3 variants with both `select_unclipped` flags, greedily forcing K=2..6.
Evidence: `greedy_N10.json` and `run.log`.

## Result

- Training gain versus v19 stayed at `+12,021.663` for every K.
- Every added trajectory was inert under exact energy selection.
- Versus the accepted v20 decoder, all gains were exactly `0.0` on seeds
  `2024`, `31337`, and `6060`, with `[0, 0]` bootstrap CIs.
- `finalist=none`; no v21 case-10 candidate from this search.

## Why this happened

On the 200-frame seed-911 training set, the oracle across all 126 variants is
`195,716.774` versus v20's `180,582.268`, so the candidate pool contains useful
frames: `149/200` frames have a strictly better trajectory than v20 selection,
with `1,789` total correctable information-bit errors. However, all candidates
use `energy_lambda=1.0`, and their energies never win selection on those frames.
The next bounded probe should tune per-trajectory `energy_lambda` before adding
more trajectories.

Track U is already closed; this is the case-10 trajectory-only path.
