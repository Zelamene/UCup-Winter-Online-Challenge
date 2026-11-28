# Case 7 T6 result — replacement search has no gate finalist

T6 seeded all eight `select_unclipped` combinations of the accepted three-trajectory
case-7 portfolio, then greedily replaced one trajectory at a time with any of the
126 T3 variants. Evidence: `greedy_N7_flags.json` and `run_N7_flags.log`.

## Result

- Best coordinated flag seed was `select_unclipped=[1, 1, 1]` at training gain
  `+1,971.9` vs v20 on seed 911.
- Its exact gate gains vs v20 were `+1,080.9` on `2024`, `+1,058.0` on `31337`,
  and `+954.7` on `6060`, all with positive CI low on gate seeds.
- It misses the required `+1,500` on both required seeds.
- Several replacements improved training from the all-unclipped start, but none
  improved the gate result beyond the `[1, 1, 1]` flag seed.
- `finalist=none`; no v21 case-7 candidate from this search.

## Interpretation

As in case 10, the best known case-7 change is a coordinated `select_unclipped`
flip, not a single-trajectory replacement. It is positive on all seeds but below
the per-case promotion bar. Single-slot replacement cannot move the accepted
portfolio to a stronger gated candidate within the current T3 pool.
