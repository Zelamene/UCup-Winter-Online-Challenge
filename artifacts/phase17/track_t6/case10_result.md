# Case 10 T6 result — replacement search has no gate finalist

T6 seeded all four `select_unclipped` combinations of the accepted two-trajectory
case-10 portfolio, then greedily replaced one trajectory at a time with any of the
126 T3 variants. Evidence: `greedy_N10_flags.json` and `run_N10_flags.log`.

## Result

- No replacement from any flag seed improved training beyond its seed state.
- Best flag seed was `select_unclipped=[1, 1]` at training gain `+1,726.8` vs v20
  on seed 911.
- Its exact gate gains vs v20 were `+1,227.2` on `2024`,
  `+1,928.0` on `31337`, and `+639.7` on `6060`.
- Seed `2024` missed the required `+1,500`; fresh `6060` had CI low `-184.2`.
- `finalist=none`; no v21 case-10 candidate from this search.

## Interpretation

The best known case-10 change is a coordinated two-trajectory energy-weight flip,
not a trajectory replacement. It is positive but below the per-case promotion bar.
Because every single replacement from every flag seed fails to improve training,
there is no bounded one-at-a-time path from v20 to a stronger case-10 portfolio in
the current T3 candidate pool.
