# v20 R+T - accepted-v19 based tuned K-spin portfolio

Status: **approved for submission; user will submit manually**. Not submitted by the agent.

Base: accepted v19 (`submissions/v19_kspin/`), judge score `2,081,900`.

Changed cases: **1, 5, 8, 10, 11**. Cases 2, 3, 4, 6, 7, 9, and 12 are byte-identical to v19. Public case 9 is byte-identical and its output SHA-256 is unchanged.

Bench-implied score range: `2,100,936` to `2,101,097` (v19 score plus the two 1,000-frame total gate gains). This is a projection, not a judge result.

## Decoder

Every changed case uses only the same 50-step structural QAIA K-spin dynamics as v19. There is no BP, min-sum, bit flipping, message passing, OSD, list decoding, per-edge state, or other forbidden post-processing. The case manifest remains a case-wrapper object with `mode: kspin` and no bSB `parity_scale` leakage into K-spin settings.

- Case 1: three-trajectory energy portfolio from Track T. Settings use `tau/dt/clip/select_unclipped/pair_gamma` of `(2.976, 0.47, 2.8, 1, 0)`, `(2.3808, 0.5405, 1.96, 1, 0.1)`, and `(2.6784, 0.47, 2.8, 1, 0)`.
- Case 10: two-trajectory energy portfolio with `(tau, pair_gamma)` of `(4.092, 0)` and `(3.72, 0.2)`.
- Cases 5, 8, 11: tuned single-trajectory K-spin from Track R. Cases 8 and 11 use `g=1.05`, `tau=6.0` / `5.0`, `dt=0.4`, `clip=6.0`; case 5 uses `g=0.98`, `tau=5.0`, `dt=0.4`, `clip=6.0`.

Maximum trajectories is three on case 1 and the unchanged case 7, two on case 10, and one elsewhere. All cases run at most 50 steps.

## Full final gate

`final_gate.json` reports `all_passed=true` on all 15 checks: strict C++17 compile, source size, 32 unit tests, offline isolation, public case-9 output, manifest validator, unchanged-case byte identity, three-way bit identity, both required 1,000-frame gates, combination gate, fresh `6060`, strict SNR robustness, strictly positive SNR offsets, NaN/Inf guard, and runtime estimate.

| Seed | Case 1 | Case 5 | Case 8 | Case 10 | Case 11 | Total |
|---|---:|---:|---:|---:|---:|---:|
| 2024 | `+3,852.3` `[+2,654.2,+5,186.6]` | `+3,668.1` `[+2,662.9,+4,632.1]` | `+2,685.5` `[+1,834.5,+3,515.8]` | `+5,727.6` `[+3,821.8,+7,643.5]` | `+3,102.7` `[+2,448.7,+3,753.8]` | `+19,036.3` |
| 31337 | `+4,888.0` `[+3,281.9,+6,479.0]` | `+2,595.1` `[+1,705.9,+3,542.0]` | `+2,438.9` `[+1,524.2,+3,347.2]` | `+6,403.4` `[+4,355.0,+8,688.7]` | `+2,872.3` `[+2,278.3,+3,555.4]` | `+19,197.8` |

All gains are versus v19 on identical cached frames with 1,000 bootstrap resamples; every CI low bound is positive.

## Combination gates

The combined build beats both single-track predecessors by more than `+1,000` on both gate seeds with positive CIs.

| Reference | Seed 2024 | Seed 31337 |
|---|---:|---:|
| T-only (better single in the final gate) | `+9,456.396` `[+7,930.177,+10,956.314]` | `+7,906.329` `[+6,347.345,+9,325.019]` |
| R-only | `+9,579.883` `[+7,420.596,+11,801.368]` | `+11,291.452` `[+8,674.189,+14,003.798]` |

Evidence: `combo_gate.json` and `combo_vs_r.json`.

## Fresh seed 6060

300 frames, all changed cases gain at least `+1,500` with positive CIs:

| Case | Gain | 95% CI |
|---:|---:|:---|
| 1 | `+4,661.7` | `[+2,366.2,+7,183.5]` |
| 5 | `+2,140.5` | `[+477.4,+4,079.7]` |
| 8 | `+2,439.4` | `[+875.1,+4,016.1]` |
| 10 | `+5,473.3` | `[+2,116.6,+8,935.5]` |
| 11 | `+4,760.4` | `[+3,566.3,+5,867.5]` |

All unchanged cases are byte-identical under `6060`.

## Limits and hashes

- Source size: `47,323` bytes, under 512 KiB.
- Worst estimated judge time: `6.125 s` on case 10, well under the `60 s` internal cap and `120 s` contest limit.
- Public case-9 SHA-256: `1BBF2BBAA56E6AD871BB6FFE7F0AC4D501C31F3CE7A684195CAFD8F1AAA8723A`.
- Source SHA-256: `0D15F67DB48FB7AC678AC1216EF0BF26B4ECD84BC512F79D359D25EB36D2FAAF`.

Track U was killed and is excluded. Submission was explicitly approved by the user; the user will submit `submission.cpp` manually. This package remains **not submitted by the agent**.
