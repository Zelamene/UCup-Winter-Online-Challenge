# Phase 17 track-U summary

## U1 equivalence

`tools/tests/test_unfold_equivalence.py` compares the float64 torch unroll with `tools/kspin_reference.decode` on cases 4 and 10 (50 frames each). Hard decisions are identical and max |x - x_ref| is 0.000e+00; see `artifacts/phase17/test_unfold_equivalence.log`.

## U2 training

- Best held-out: 11193 errors at step 0, BER 0.034546296.
- Total wall time: 11372.8 s.
- Checkpoint(s): `unfold_N1296.pt`.

### Held-out curve (seed 4242, 500 frames)

| step | errors | BER |
| ---: | ---: | ---: |
| 0 | 11193 | 0.034546296 |
| 50 | 12496 | 0.038567901 |
| 100 | 13022 | 0.040191358 |
| 150 | 18531 | 0.057194444 |
| 200 | 12886 | 0.039771605 |
| 250 | 16427 | 0.050700617 |
| 300 | 18755 | 0.057885802 |
| 350 | 16378 | 0.050549383 |
| 400 | 19957 | 0.061595679 |
| 450 | 15803 | 0.048774691 |
| 500 | 14319 | 0.044194444 |

## U3 case-4 gate (exact numpy decoder versus v19 cache)

Source: `u3_gate_early_0500.json`.

| seed | role | frames | baseline errors | candidate errors | gain | 95% CI | gate |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| 2024 | required | 1000 | 21732 | 28532 | -11823.25 | [-13856.81, -9648.64] | FAIL |
| 31337 | required | 1000 | 21407 | 27209 | -10415.68 | [-12425.28, -8326.75] | FAIL |
| 6060 | fresh | 1000 | 21293 | 27088 | -10454.01 | [-12630.13, -8307.42] | FAIL |

Recommendation: **KILL track U**

## Integration note

No exporter or final-gate files were touched. The learned candidate uses per-step `beta`/`g` and `tau_cls`/`xi_cls`/`beta_cls`. Main-worktree commits `2d69328` and `043f01e` add token-gated exporter and validator support for those taps. If U3 passes, use those tools directly; no exporter edits are needed here. Any U manifest must pass each case as a wrapper object (`{"4": {...}}`), not a bare trajectory dict, so the kspin mode and combine rule are inherited correctly.
