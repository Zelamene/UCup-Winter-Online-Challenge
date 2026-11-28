# Phase 17 integration note

- This worktree only implements U1 (torch unroll), U2 (trainer), and U3 (exact case-4 gate). Exporter and final-gate files were not touched.
- The learned candidate needs per-step `beta` and `g` arrays plus `tau_cls`, `xi_cls`, `beta_cls` class multipliers. The current exporter cannot represent those; if U3 passes, exporter extensions must be implemented in the main worktree.
- When exporting a U manifest, pass each case as a wrapper object, e.g. `{"4": {"mode": "kspin", "combine": "energy", "dt": ..., "trajectories": [...], ...}}`. Do not pass a bare trajectory dict: it can inherit the base case's `bsb` mode and pull in bsb-only keys such as `parity_scale` and `lambd`.
- Concrete correct shape reference: `artifacts/phase17/v20_r_configs.json` in the main worktree.
- The v19 baseline cache used here was copied from the main worktree's verified `artifacts/baseline_cache_v19` (48 valid files; case-4 seeds 4242/2024/31337/6060 present).
- Main-worktree commit `d0ec341` adds `--combo-reference PATH` to `tools/phase17_final_gate.py`; if U passes and a combined candidate is proposed, use that flag so the +1000 combination gate runs as part of final acceptance. This worktree did not run or edit the final gate.
- Main-worktree commits `2d69328` and `043f01e` add token-gated exporter support for per-step `g`/`beta` and two-entry `tau_cls`/`xi_cls`/`beta_cls` in `tools/export_submission_cpp_v3.py` and matching validation in `tools/validate_submission_v3.py`. If U3 passes, the exporter + validator + final-gate path is ready end-to-end; no exporter edits are needed in this worktree.
