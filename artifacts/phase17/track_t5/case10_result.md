# Case 10 T5 result — `energy_lambda` is inert for K-spin

T5 kept the accepted v20 two-trajectory start and added 12 shortlisted variants at
six `energy_lambda` multipliers with both `select_unclipped` flags (210 total
variants). Evidence: `greedy_lambda_N10.json` and `run.log`.

## Result

- Training gain versus v19 stayed at `+12,021.663` for every K.
- Every added trajectory was inert, and all gate gains versus v20 were exactly
  `0.0` on seeds `2024`, `31337`, and `6060`.
- `finalist=none`.

## Root cause

`energy_lambda` is parsed and validated by `tools/export_submission_cpp_v3.py`,
but the K-spin energy-combine path calls `kspin_energy_score(...)`, which has no
`energy_lambda` argument. Its parity weights come from `g` and `clip`, and
`select_unclipped` chooses raw versus clipped parity LLRs. Therefore λ multipliers
do not change any K-spin trajectory or energy; T5 was a no-op by construction.

Do not run the analogous case-7 λ probe. The next bounded trajectory search must
replace/tune the accepted portfolio's actual selection fields: trajectory config
(`tau`, `dt`, `g`, `clip`, `pair_gamma`) and `select_unclipped`.
