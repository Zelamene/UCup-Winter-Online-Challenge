# Track U early-kill decision (step 500)

## Decision

**KILL track U.** Segments 6–8 were not run.

## Evidence

Early gate: `tools/phase17_u3_gate.py --checkpoint artifacts/phase17/segments/latest_0500.pt --output artifacts/phase17/u3_gate_early_0500.json`.

| seed | role | baseline errors | candidate errors | gain | 95% CI | gate |
| ---: | :--- | ---: | ---: | ---: | :--- | :--- |
| 2024 | required | 21,732 | 28,532 | -11,823.25 | [-13,856.81, -9,648.64] | FAIL |
| 31337 | required | 21,407 | 27,209 | -10,415.68 | [-12,425.28, -8,326.75] | FAIL |
| 6060 | fresh | 21,293 | 27,088 | -10,454.01 | [-12,630.13, -8,307.42] | FAIL |

Both required seeds miss the +2,000 gain requirement by more than 12,000 score units, and every confidence interval is entirely negative. This is not a close miss.

Held-out BER (seed 4242, 500 frames) never improved over exact v19 step 0 (11,193 errors). Learned checkpoints produced 12,496 / 13,022 / 18,531 / 12,886 / 16,427 / 18,755 / 16,378 / 19,957 / 15,803 / 14,319 errors at steps 50–500. The best checkpoint therefore remained the unchanged v19 step-0 model.

## Caveat found after the run

In the segmented trainer invocation, the kappa switch compared the segment-local index against `settle_at`, so kappa stayed at 4 through step 500 instead of switching to 8 at step 400. This was corrected in `tools/train_unfold_kspin.py` after the kill decision. It does not change the KILL recommendation: the observed regression is far too large and the held-out curve never approached v19.

## Scope

No commits, pushes, exporter edits, or final-gate edits were made in this worktree.

## Superseding note (gradient bug found after v20)

This KILL was based on a trainer that used a straight-through clamp, which backpropagated through the ~87% of spins pinned at `±1` as if they were not clamped. The rising training loss reported with the result is consistent with that wrong gradient. The exact hard path now uses the true clamp derivative, training uses the user-approved soft-wall backup, and a mandatory gradient sanity check has been added. See `gradient_fix_notes.md` and `gradient_sanity_soft_wall.json` / `gradient_sanity_hard_wall.json`.

The historical gate numbers above are unchanged. The KILL is superseded for planning only: a bounded case-4 re-pilot must pass the same U3 gate before Track U can enter v21.
