# Published-sample SNR/noise check for v21

## Method

- Compiled `submissions/v21/submission.cpp` to `v21.exe` with the strict C++17 command from `tools/phase17_final_gate.py`.
- Ran `tools/eval_publish_set.py` on all 36 files in `Problem statements/publish_20261125`.
- Ran `artifacts/phase18/sample_eval/eval_single.py` on the original `publish.in` / `publish.ans` pair (`1944 1458 500 10.3`).
- Parsed raw channel noise from each sample's LLR hard decisions and answers; compared with `theoretical_raw_ber(noise_scale=1.00112, snr=header_snr)`.
- Compared v21 sample BER/score with the nominal local bench prediction derived from `artifacts/phase18/final_v21/v20_gate_1000.json` (v21 candidate errors, seeds 2024+31337, 1000 frames each, `noise_scale=1.00112`, `llr_sigma="nominal"`).
- Parsed the sample `H` matrices and compared them with `tools/real_h_generator.py`, which assumes check row weight 7.

## Results

### Header SNR and noise level

Bench nominal SNR by rate: `6.0 / 9.0 / 10.5 dB`.

Published-sample SNRs:

| Sample block | R=1/2 | R=2/3 | R=3/4 | Delta vs nominal |
|---|---:|---:|---:|---|
| `01`–`12` | 6.8 | 9.6 | 11.0 | +0.8 / +0.6 / +0.5 |
| `13`–`24` | 6.1 | 10.0 | 10.6 | +0.1 / +1.0 / +0.1 |
| `25`–`36` | 7.0 | 9.1 | 11.5 | +1.0 / +0.1 / +1.0 |
| original `publish` | — | — | 10.3 | −0.2 |

Inferred effective `noise_scale` from raw hard BER is `0.991–1.018` across all 37 inputs, centered on the bench value `1.00112`. Therefore the header SNR is the real SNR; there is no hidden extra noise and no globally mis-stated SNR.

### v21 on every sample

- 36 new samples: total score `7,811,970`; full per-case scores in `v21_publish_eval.json`.
- Original `publish`: errors `12,753 / 729,000`, BER `0.017493827`, score `175,712` at 10.3 dB.
  The nominal bench prediction for case 9 at 10.5 dB is BER `0.014208`, score `184,746`; the gap is consistent with 0.2 dB less SNR.

At higher-than-nominal SNRs, v21 generally beats the nominal bench prediction, as expected. A few samples are far worse than nominal bench despite higher SNR (notably samples `13`, `22`, `29`); those are explained by the `H` ensemble, not channel noise.

### Structural discrepancy in sample `H`

The statement and bench generator use check row weight 7. Published samples use row weights 5, 6, 7, 8, or 9, constant within each file. Examples:

- sample `01`: row weight 9
- sample `13`: row weight 9
- sample `22`: row weight 8
- sample `29`: row weight 5
- original `publish`: row weight 7

A controlled probe at nominal case-1 settings (`N=648`, `K=324`, SNR 6.0, seed 2024, 1000 frames) gave:

| Check row weight | v21 score |
|---:|---:|
| 6 | 155,385 |
| 7 | 142,415 |
| 8 | 114,757 |
| 9 | 94,657 |

Weight 7 exactly reproduces the local bench score (`142,415`). The official v21 score for case 1 is `142,049`. This confirms the hidden judge case 1 uses the bench-style weight-7 ensemble, not the weight-9 samples. Official-vs-bench per-case deltas are within roughly ±2k except cases 4 and 7, which are ahead of bench by 9.4k and 3.8k; see `compare_judge_bench.py`.

## Decision

No retune. The published SNRs are deliberate off-nominal examples, the noise scale matches the bench calibration, and the hidden judge scores match the nominal weight-7 bench. Retuning to the published sample SNRs or row weights would optimize the wrong operating point and is likely to reduce the accepted score.

No judge submission was made.
