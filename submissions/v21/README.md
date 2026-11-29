# v21 shared-exact portfolio submission

- Status: **Accepted**, score `2,123,197`, `+20,313` over accepted v20 (`2,102,884`).
- Submitted manually by the user; the agent did not submit.
- Source: `submission.cpp`, copied from `artifacts/phase18/v21_build/submission.cpp`.
- Source SHA-256: `38BE5071CE25AD7C61541E30652729750679D150EE3677946DDB53D341768BDA`.
- Source size: `56,051` bytes.
- Changed cases versus v20: `1`, `4`, `7`, `10`.
- Unchanged cases versus v20: `2`, `3`, `5`, `6`, `8`, `9`, `11`, `12`.
- Official judge result: `judge_result.json`.
- Manifest: `manifest.json`.

This version keeps all QAIA trajectories and decoder dynamics unchanged. Only cases `1`, `4`, `7`, and `10` opt into the shared exact codeword-likelihood portfolio scorer, replacing incomparable per-trajectory energy scores with one exact likelihood per candidate.
