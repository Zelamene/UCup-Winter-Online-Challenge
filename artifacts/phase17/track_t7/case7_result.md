# Case 7 T7 result — pair search has no finalist

T7 evaluated `93,752` two-slot replacement states (from both the accepted start and
the all-unclipped start) and gated the 24 strongest training states. Evidence:
`pairs_N7.json` and `run_N7.log`.

## Result

- Best training state was the coordinated flag flip `select_unclipped=[1, 1, 1]`,
  gain `+1,971.9` vs v20 on seed 911.
- Its gate gains were `+1,080.9` on `2024`, `+1,058.0` on `31337`, and `+954.7`
  on `6060`.
- It misses the required `+1,500` on both required seeds.
- Every replacement of a trajectory config gated worse than the pure flag flip.
- `finalist=none`; no v21 case-7 candidate from the pair search.

## Decision

Case-7 trajectory work is closed. The current T3 pool cannot produce a per-case
gate finalist under the exact energy combine. No v21 candidate exists.
