# Phase 22: better combining of six v21 candidates, offline

Goal: recover part of the Phase 19 K=6 oracle gap without any new decoding for
this selection-rule phase.  BER counts wrong **information bits** only; parity
bits do not count.

## Setup checks

- Rebuilt diagnostic v21 binary with `artifacts/phase19/candidate_scorer/compile_diag.py`.
- `dump_candidates.py` now saves `answers` into each `.npz`.
- Regenerated Phase 19 dumps for cases `1,4,7,10`, seeds `911,2024,31337,6060`.
- Sanity check passed exactly: 16/16 dumps match `oracle_gap_all_seeds.json`
  realized errors, oracle errors, and oracle-minus-realized score.
- R0 reproduces v21 to the bit on all checked dumps.

Bit convention checked against v21 C++: hard info bit `1` means spin `-1`
(shared-exact spin is `1 - 2*hard`).  R1 voting is done directly on
information bits, avoiding spin-sign ambiguity.

## Rules evaluated

Artifacts: `artifacts/phase22/selection_rules.py`.

- `R0`: v21 argmin shared-exact energy.
- `R1`: weighted bitwise vote, `w=exp(-(E-Emin)/T)`, `T=2`.
- `R1b`: R1 with duplicate codewords merged first.
- `R2`: R1 with `T in {0.5,1,2,4,8,inf}`; `inf` is plain majority.
- `R3`: energy-weighted medoid by weighted Hamming distance.
- `R4`: `energy + alpha * distance_to_others`, `alpha` from coarse grid.

Tie behavior: energy-argmin candidate, exact strict comparisons, no fitting.
Rule/T/alpha selection uses seed `911` only; gate uses `phase17_track_t.compare`
with 1,000 paired-bootstrap resamples on seeds `2024`, `31337`, and `6060`
at `1,000/1,000/300` frames.

## Result

`any_pass=false`.  No changed case passed the `+2,000` per-case / positive
CI-lower-bound rule on all three gate seeds.

Outputs:

- `sanity_check.json`
- `diagnostics.json`
- `gate.json`

### Seed-911-selected rules and gate gains

| case | chosen rule | train gain | s2024 | s31337 | s6060 |
|---:|---|---:|---:|---:|---:|
| 1 | `R2_T4` | +53.1 | 0.0 | +115.3 | +72.3 |
| 4 | `R2_T0.5` | +16.0 | +6.7 | +2.3 | 0.0 |
| 7 | `R2_T8` | +13.9 | -19.7 | +5.4 | +82.3 |
| 10 | `R0` | 0.0 | 0.0 | 0.0 | 0.0 |

### Diagnostics (summed over 16 case-seed dumps)

- K=6 oracle gap: `+114,970.0` score.
- R1 weighted vote gain: `+278.1`.
- R1b weighted vote gain: `+278.1`.
- Plain majority gain: `-62,353.8`.
- Frames with a zero-error candidate not chosen: `255`.
- Frames R1 recovers a zero-error output: `26`.
- Frames every candidate is wrong: `8,925`.
- Every-candidate-wrong frames where vote reduces bit errors: `66`.
- Vote changes output: `151`; helps `94`, hurts `45`, neutral `12`.

Conclusion: the large Phase 19 oracle gap is not recoverable by these offline
consensus/selection combiners on already-saved candidates.  No C++/v22 work is
started from Phase 22; no judge submission is made.  The remaining opportunity
is better trajectory diversity, not better voting among the current six.

## Wave 1 additions

- **Case 2 K-spin:** `case2_wave1_kspin.json`, cached 48-variant pool
  `case2_wide_pool_seed911.npz`; pure K-spin K=2..6 `any_pass=false`.
- **Case 2 Bsb:** `case2_bsb_wide_pool.json`, Bsb pool 32; `any_pass=false`.
- **Case 5/8/11 K-spin wide pools:** `case{5,8,11}_kspin_wide_pool_result.json`,
  pool size `58`, cached per-trajectory seed-911 results; `any_pass=false`.
- **R=3/4 Bsb portfolios:** `case{2,3,6}_bsb_wide_pool.json`,
  `any_pass=false`.  `case9`/`case12` pools are cached in `*_configs.json`, but
  the long `N=3888` run timed out before finalists were written.
- Gate baseline is accepted v21 `submissions/v21/submission.cpp`, not untuned
  K-spin `base_spec` or v19-only cache.

## Wave 2 additions

`tools/bsb_vectorized.py` adds compliant QAIA-only optional nonlinearities on
K-spin: inner `power`/`tanh` spin shaping inside check products, outer
`tanh` saturation, scalar `momentum_gamma`, `g(t)` ramp, `pump_power`, `tau_cls`,
`xi_cls`, and one deterministic mid-run perturbation inside the same trajectory.
No BP, no per-edge state, no extra trajectory, 50-step cap preserved.

`artifacts/phase22/wave2_case4_prototype.py` prototypes Case 4.  The first
`1,000`-frame screen on seeds `2024`/`31337` was not completed within `12h`;
partial results were strongly negative (`inner_power_0.3`, `inner_tanh_*`,
etc.) and no `wave2_case4_prototype.json` was written.

## Wave 3 additions

`tools/export_submission_cpp_v3.py` adds `(n, k, rw, snr_bucket)` dispatch.
`rw` is computed from `cols.size()/m`; `snr_bucket` is half-dB
`floor(snr*2+0.5)`.  rw=7 nominal v21 remains byte-identical; tuned branches
can match `rw`, `snr_bucket`, or wildcard `snr_bucket=-1`.  `publish_20261125`
can use the same fields for insurance matching; no rw!=7 tuned branches are
submitted here.

## Parallel tracks

- Case 2 wide pool: `case2_wide_pool.json` plus
  `case2_wide_pool_seed911.npz`, `48` unique K-spin variants cached on seed
  `911`, ready for a greedy shared-exact search.
- Case 6 K-spin pilot: `case6_kspin_tuning.json`.  Step-0 baseline fix means
  comparison is against accepted v21, not untuned K-spin `base_spec`; `gate_passed=false`.
  The K-spin portfolio beats untuned K-spin but not v21 Bsb on case 6.
