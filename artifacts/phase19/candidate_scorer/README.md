# Phase 19: six-candidate dump, oracle gap, and seed-911 scorer

## What was run

- Used the accepted v21 decoder unchanged except for a diagnostic build that writes a binary dump to `TAP_DIAG_PATH`; stdout remains judge-format and selection is untouched.
- Dumped all six final candidates per frame on the cached frames for cases `1, 4, 7, 10` and seeds `911, 2024, 31337, 6060`.
- For each candidate: exact shared energy, info-hard decisions, exact info-bit errors, `mean_abs_x`, and saturated-spin fraction.
- Computed the best-of-six oracle and compared it with the shared-exact selection realised by v21.
- Fit an 8-parameter scorer on disjoint training seed `911` only:
  `score = exact_energy + offset[trajectory] + w_mean * mean_abs_x + w_sat * sat_frac`.
- Built a strict candidate binary that uses that scorer only for cases `1, 4, 7, 10`; all other cases remain byte-identical to v21.
- Gated candidate vs v21 on seeds `2024`/`31337` at 1,000 frames and fresh seed `6060` at 300 frames, using `+2k` gain and positive 95% paired-bootstrap CI.

## Kill-rule check

The K=6 oracle gap is far above the `~3k` kill threshold on every case and seed:

| Case | Seed 911 | Seed 2024 | Seed 31337 | Seed 6060 |
|---:|---:|---:|---:|---:|
| 1 | 8,187 | 9,252 | 9,963 | 10,025 |
| 4 | 8,620 | 7,514 | 8,010 | 7,580 |
| 7 | 5,081 | 6,928 | 7,192 | 7,566 |
| 10 | 4,708 | 4,927 | 4,355 | 5,063 |

So the kill rule did **not** trigger: there is real headroom inside the existing six trajectories. The consolidated table is `oracle_gap_all_seeds.json`. The full per-frame dumps are written locally as `dumps/dump_N*_s*_f*.npz` by `dump_candidates.py`; they are regenerable and excluded from the commit because of size. `oracle_gap_from_cache.py` independently reproduces the seed-911 gaps from the pre-existing per-trajectory caches.

## Seed-911 scorer fit

Training fit recovered only a small part of that headroom:

| Case | v21 errors | fitted errors | oracle errors | training score gain |
|---:|---:|---:|---:|---:|
| 1 | 3,271 | 3,235 | 2,709 | +481 |
| 4 | 5,416 | 5,378 | 4,441 | +306 |
| 7 | 6,258 | 6,206 | 5,567 | +362 |
| 10 | 5,256 | 5,214 | 4,716 | +348 |

Parameters are in `scorer_params_seed911.json`. The fitted offsets/feature weights overfit the training frames and do not transfer.

## Gate result

All four changed cases failed on all three gate seeds. Every unchanged case was byte-identical to v21.

| Seed | Case | Gain vs v21 | 95% CI | Result |
|---:|---:|---:|---|---|
| 2024 | 1 | -414.5 | [-1000.8, +218.6] | FAIL |
| 2024 | 4 | -1243.4 | [-1955.4, -563.0] | FAIL |
| 2024 | 7 | -952.2 | [-1765.7, -75.4] | FAIL |
| 2024 | 10 | -966.8 | [-1599.9, -390.6] | FAIL |
| 31337 | 1 | -159.5 | [-869.6, +546.5] | FAIL |
| 31337 | 4 | -1348.6 | [-2146.2, -558.8] | FAIL |
| 31337 | 7 | -506.3 | [-1198.6, +158.4] | FAIL |
| 31337 | 10 | -1351.0 | [-2078.7, -664.2] | FAIL |
| 6060 | 1 | -716.0 | [-2215.5, +661.0] | FAIL |
| 6060 | 4 | -696.9 | [-2206.9, +696.4] | FAIL |
| 6060 | 7 | -1845.2 | [-3161.8, -773.7] | FAIL |
| 6060 | 10 | -830.7 | [-1770.6, +116.1] | FAIL |

Full gate reports: `gate_seed2024_31337.json`, `gate_seed6060.json`.

## Decision

Do **not** adopt the scorer. Exact shared energy is already the better selection rule for these finalists, despite the large best-of-six oracle gap. The productive next direction is widening trajectory diversity rather than refining selection among the current six.

No judge submission was made.
