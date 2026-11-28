# Case 7 T4 result — no six-trajectory gain

T4 started from the accepted v20/v19 three-trajectory case-7 portfolio and tried all
126 T3 variants with both `select_unclipped` flags, greedily forcing K=4..6.
Evidence: `greedy_N7.json` and `run_N7.log`.

## Result

- Training gain versus v19 stayed at `0.0` for every K; case 7 is unchanged in v20.
- Every added trajectory was inert under exact energy selection.
- Versus the accepted v20 decoder, all gains were exactly `0.0` on seeds
  `2024`, `31337`, and `6060`, with `[0, 0]` bootstrap CIs.
- `finalist=none`; no v21 case-7 candidate from this search.

## Why this happened

On the 300-frame seed-911 training set, the oracle across all 126 variants is
`177,868.775` versus the accepted portfolio's `161,236.853`, so the pool contains
useful frames: `231/300` frames have a strictly better trajectory than the accepted
selection, with `2,265` total correctable information-bit errors. As in case 10,
all candidates use `energy_lambda=1.0`, and their energies never win selection on
those frames. The next bounded probe is per-trajectory `energy_lambda` tuning after
the case-10 probe.

Track U is already closed; this is the case-7 trajectory-only path.
