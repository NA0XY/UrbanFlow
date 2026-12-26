# 3-hour-lead results (December 2026)

Small result files copied from the training server. Model checkpoints, tensor
caches and training data are not in git.

- `v4/`: run `gatv2_lead3_v4` (no rain forecast). `test_eval*` and `lead_eval_v4.json` hold the 2025 test scores.
- `v5/`: run `gatv2_lead3_rain_v5`, which is given the actual rain for the 3 forecast hours. `lead_eval.json` and `score_v5.log` hold the 2025 test scores.
- `calibration/`: the hazard-engine calibration sweep, the chosen settings (`config_calibrated_v4.yaml`) and the label checks.
- `scripts/`: one-off scripts used for the v4 review and the perfect-rain baseline check.

The steps that produced these are in `docs/urbanflow/11_RETRAIN_RUNBOOK.md`.
