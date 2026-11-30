# Phase 20: label-free exact-energy screen for trajectory diversity

## Idea

Phase 19 showed that a better selector over the existing six candidates could
not beat v21, even though an oracle over those same six had several thousand
points of headroom.  The next lever is therefore not selection but **diversity**:
make the six trajectories themselves explore more useful low-energy codewords.

The screen deliberately ignores labels.  For a fixed v21 six-trajectory
portfolio, a candidate trajectory is useful if it lowers the minimum
**exact shared-exact energy** over the portfolio on more frames.  Exact energy
is the same quantity v21 already uses for final selection: lower is better.
This signal is much denser than BER and can rank many more candidates cheaply.

## Method

- Changed cases: `1`, `4`, `7`, `10`.  All other cases remain byte-identical.
- Base portfolio: accepted `submissions/v21/manifest.json` finalists.
- Screen frames: `3,000` unlabeled frames per case (`1,000` frames each on
  training seeds `911`, `1001`, `1337`), generated with
  `noise_scale=1.001120` and `llr_sigma="nominal"`.
- Candidate grid: for each of the six v21 trajectories, vary only `xi`,
  `delta`, `beta`, `g`, or `tau` (the initial-state scale) by modest
  multipliers around the trajectory's existing v21 value.  All other trajectory
  fields are inherited unchanged from that v21 trajectory.  This yields 120
  distinct candidates per case plus the six base trajectories.
- Score: for each candidate and each possible replacement slot `0..5`, count
  frames where replacing that one v21 trajectory with the candidate makes the
  six-trajectory exact-energy minimum strictly smaller.  Rank by
  `(improve_fraction, average_reduction)`; ties on the primary metric are not
  expected to matter for the chosen finalists.

The screen uses the patched `--hards` harness.  A dummy all-zero answer block
is appended only to satisfy the harness reader; **no answer data is used in the
screen**, and the returned error arrays are discarded.

## Results

Top replacement per changed case, from `energy_screen_results.json`:

| case | replaced slot | knob | improve fraction | average reduction |
|---:|---:|---|---:|---:|
| 1  | 3 | `beta *= 0.8` | 0.2723 | 13.20 |
| 4  | 5 | `beta *= 0.8` | 0.3637 | 23.17 |
| 7  | 3 | `beta *= 0.8` | 0.3400 | 19.99 |
| 10 | 4 | `beta *= 0.8` | 0.3720 | 26.33 |

The strongest signal is a lower `beta` on one trajectory in each changed case.
Replacing four trajectories gives a candidate portfolio with clear label-free
energy gains, but this does **not** by itself prove a BER gain.  The candidate
must pass the higher-power paired BER gate before it can be considered.

Artifacts:

- `screen_energy.py`: candidate enumeration and label-free screen.
- `energy_screen_results.json`: ranked top 40 candidates per case.
- `screen_energies_N*.npz`: per-frame energies for the base six and all 120 candidates.
- `build_candidate.py`: builds a manifest/binary from the rank-`k` top pick per case.
- `candidate_manifest_top1.json`, `candidate_top1.cpp`, `candidate_top1.exe`: top-1 candidate.
- `candidate_picks_top1.json`: exact replacement slots and configs.
- `gate_top1_smoke100.json`: 100-frame smoke gate output.  It is inconclusive:
  at 100 frames one error is worth roughly 4k score points, so the observed
  ±1–4k swings are below the resolution required for a +1k rule.
- `gate_top1_5000.json`: **not written**.  The 5,000-frame/seed gate was
  terminated after ~10 hours because it appeared stalled on seed `2024`,
  case `10`.
- `gate_top1_partial_seed2024.log`: the partial case results recovered from the
  terminated gate output.

## High-power gate outcome (incomplete, but decisive for top-1)

The full 3-seed 5,000-frame gate did not complete, but seed `2024` already
broke the decision rule:

| seed | case | gain | CI | pass |
|---:|---:|---:|---|:---:|
| 2024 | 1 | +17.4 | [-564.0, +591.1] | no |
| 2024 | 4 | +64.3 | [-630.7, +679.9] | no |
| 2024 | 7 | -938.7 | [-1522.9, -356.5] | no |
| 2024 | 10 | -2815.4 | [-3383.7, -2216.4] | no |

All unchanged cases on seed `2024` were byte-identical before termination.
Cases `7` and `10` are significantly negative at 5,000 frames, so the
top-1 one-swap candidate is **rejected** and no judge submission is made.

## Stacked fallback

`stack_replacements.py` built greedy multi-swap candidates from cached
energies without re-decoding.  The first swap is the same top-1 choice
above; later swaps have much smaller label-free gains and the case-10 stack
eventually makes an average-reduction-negative move.  Given the strong
negative BER result for the one-swap candidate, stacked candidates were not
gated in this pass.

- `stack_replacements.py`, `stacked_replacements.json`: greedy multi-swap
  fallback from cached energies.
- `build_stacked.py`, `candidate_manifest_stack2.json`,
  `candidate_picks_stack2.json`: two-swap-per-case fallback artifacts (not
  BER-gated).

## Decision rule

The high-power gate uses `phase18_v20_gate.py` with:

- `5,000` frames per seed,
- seeds `2024`, `31337`, `6060` (disjoint from screen seeds),
- changed cases `1 4 7 10`,
- minimum gain `+1,000`,
- `1,000` paired bootstrap resamples,
- requirement that the bootstrap CI lower bound be positive,
- unchanged cases must produce byte-identical output.

No judge submission is made from this phase.  The accepted v21 score remains
`2,123,197` unless a later explicitly approved submission changes it.
