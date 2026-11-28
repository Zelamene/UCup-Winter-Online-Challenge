# Case 10 T7 result — exhaustive pair search has no finalist

T7 evaluated all `15,876` ordered two-trajectory states from the 126-variant T3
pool and gated the 24 strongest training states. Evidence: `pairs_N10.json` and
`run_N10.log`.

## Result

- Best training state was the already-known coordinated flag flip
  `select_unclipped=[1, 1]`, gain `+1,726.8` vs v20 on seed 911.
- Its gate gains were `+1,227.2` on `2024`, `+1,928.0` on `31337`, and `+639.7`
  on `6060`, with fresh CI low `-184.2`.
- No other pair beat it on training, and every other top-24 state gated worse.
- `finalist=none`; no v21 case-10 candidate from the pair search.

## Interpretation

The current T3 candidate pool is exhausted for case 10 under the exact energy
combine. The only positive change is the coordinated unclipped-weight flip, and it
misses the required `+1,500` per-case bar. Case-10 trajectory work is closed.
