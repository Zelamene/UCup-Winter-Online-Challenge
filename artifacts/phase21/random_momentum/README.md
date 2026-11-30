# Phase 21: random-momentum diversity, BER-gated

## Idea

Phase 20 showed that label-free exact-energy gains do not transfer to BER.
This phase tests the remaining diversity knob directly: keep the accepted v21
trajectory parameters and change only the initial momentum state `y`.  The
channel state `x` is still `tanh(llr/tau)`; for a nonzero scale, `y` is sampled
once per trajectory as `N(0, scale^2)` with a deterministic per-case seed.

The screen is Python-only and scores **BER score gain** on identical frames.
It uses `1,000`-resample paired bootstrap CIs.  Exact shared-exact energy is
used only to select among the six candidate trajectories, exactly as in v21.

## Scope and constraints

- Cases: `7` and `10` only.
- Seeds used in this run: `2024`, `31337`.
- Frames: `1,000` per seed per case.
- Generation: `noise_scale=1.001120`, `llr_sigma="nominal"`.
- Portfolio: the six accepted v21 finalists from
  `artifacts/phase18/v21_build/finalist_configs.json`.
- Decoder: 50 steps, at most six trajectories, no BP/min-sum/bit-flip/message
  passing/OSD, no per-edge state, no labels at inference.
- Variants: five global scales (`0.01`, `0.03`, `0.1`, `0.3`, `1`) plus six
  one-slot variants at scale `0.1`: 11 total.
- Kill rule recorded per case: minimum gain over both seeds must be at least
  `+1,500`; otherwise `pass=False`.

## Result

`any_pass=False`.  No case and no variant cleared `+1.5k` on both seeds.

| variant | case 7 min gain | case 10 min gain | pass |
|---|---:|---:|:---:|
| `all_y0_0.01` | -716.1 | -2085.8 | no |
| `all_y0_0.03` | +201.6 | -1180.3 | no |
| `all_y0_0.1` | -411.3 | -925.4 | no |
| `all_y0_0.3` | +16.3 | -661.3 | no |
| `all_y0_1` | -5473.7 | -13356.9 | no |
| `slot0_y0_0.1` | -207.9 | -981.2 | no |
| `slot1_y0_0.1` | -433.8 | -759.2 | no |
| `slot2_y0_0.1` | -92.6 | -58.0 | no |
| `slot3_y0_0.1` | -104.4 | -792.0 | no |
| `slot4_y0_0.1` | -235.0 | -154.8 | no |
| `slot5_y0_0.1` | -472.9 | +23.2 | no |

Best minimum gain was only `+201.6` for case 7 (`all_y0_0.03`) and `+23.2`
for case 10 (`slot5_y0_0.1`).  Two single-seed case-10 gains barely cleared
`+1.5k` (`+1502.2` and `+1529.3` on seed `2024`), but each was paired with a
negative gain on seed `31337`.  Scale `1` was strongly destructive on both
cases and both seeds.

Full per-seed gains, baseline/candidate error counts, CIs, and elapsed times
are in `random_momentum_screen.json`.

## Artifacts

- `screen.py`: Python random-momentum BER screen.
- `random_momentum_screen.json`: authoritative output of the completed run.

## Decision

The screen failed the phase-21 kill rule.  No C++ implementation, no v22 gate,
and no judge submission are started from this phase.  Accepted v21 at
`2,123,197` remains the best accepted submission.

Seed caveat: this run used the historical gate pair `2024`/`31337`.  The older
disjoint-training rule would use seeds outside `2024`, `31337`, and `6060`.
Because no variant passed on the launched pair and case 7 never cleared
`+1.5k` on even one seed, there is no positive signal that would justify a
rerun with a different pair.
