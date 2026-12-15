# Phase V execution state

The active checkout is `D:/IIT`, branch `research/development`. The Phase IV reference is `fd35e34`. The confirmatory partition remains sealed. All execution described here uses the training, calibration or development partitions.

| Workstream | Recovered state and artifacts |
| --- | --- |
| Phase IV baseline | Unit tests, exact model and adapter integrity recovered. Independently replayed development analyses are in `results/runs/phase5_phase4_repro`. |
| Exact NF4 collection | 432/432 rows recovered with no missing candidates. Inputs, labels, symbolic verification and predictions are stored locally under `data/processed/phase5`. The legacy inputs and candidates remain for provenance. |
| FT01-V2 and FT02-V2 | Both completed 24 optimizer steps and reloaded before recovery. Selected checkpoint and full histories are in `checkpoints/qwen-phase5/<variant>/run_summary.json`. |
| Phase V monitoring | Model files in `checkpoints/phase5/monitors`. Aggregate metrics, learning curves and calibration plots in `results/phase5/monitors`. |
| Regulation and integration | Historical trajectories in `results/runs/phase4_regulation`, exact-source template-held-out trajectories in `results/runs/phase5_trajectories_v2`, and executable action-value models in `checkpoints/phase5`. The first Phase V trajectory pilot in `results/runs/phase5_trajectories` shared templates across fits and is excluded from the held-out analysis. Call-matched recovery is recorded in `results/runs/phase5_matched_sampling_recovery.log`. |
| FT03 | Complete. The two single-objective adapters were scored on both objectives before the joint run was launched. The joint training and evaluation logs are `results/runs/phase5_ft03.log` and `results/runs/phase5_ft03_eval.log`. The full-field review audit is in `results/phase5/review_fields.json`. |

## Recovery commands

Run in PowerShell from the project root. The original FT01-V2 and FT02-V2 and the joint command skip training when a completed run summary exists. For a partial future run with a saved resume contract, rerun the same `scripts.train_qlora` command from the driver with `--resume-from-checkpoint checkpoints/qwen-phase5/<variant>/checkpoint-<step>`. The trainer checks the original configuration and dataset hashes plus adapter, optimizer, scheduler, RNG and trainer state files. The completed historical runs predate this contract. Scripts using the GPU should run sequentially.

```powershell
$env:PYTHONPATH = 'src'
python -m scripts.phase5_exact prepare
.\.venv-gpu\Scripts\python.exe -m scripts.phase5_exact collect
python -m scripts.phase5_data
pwsh -NoProfile -File scripts/run_phase5_training.ps1
.\.venv-gpu\Scripts\python.exe -m scripts.phase5_eval
pwsh -NoProfile -File scripts/run_phase5_training.ps1 -Joint
.\.venv-gpu\Scripts\python.exe -m scripts.phase5_eval --joint-only
.\.venv-gpu\Scripts\python.exe -m scripts.phase5_eval --review-fields-only
python -m scripts.plot_phase4_training --phase phase5
python -m scripts.phase5_monitors
python -m scripts.train_phase3_monitors --features data/processed/phase5/monitor_features.jsonl --output results/phase5/monitors --checkpoints checkpoints/phase5/monitors --run-id phase5-mc01-mc06-exact-nf4-development --paired-development
.\.venv-gpu\Scripts\python.exe -m scripts.phase5_trajectories --out results/runs/phase5_trajectories_v2
python -m scripts.phase5_action_values
python -m scripts.phase5_action_values --root results/runs/phase5_trajectories_v2 --name exact_action_values
.\.venv-gpu\Scripts\python.exe -m scripts.phase5_matched_sampling
python -m scripts.analyze_phase4 --feature-output data/processed/phase5/phase4_reproduced_features.jsonl --output results/runs/phase5_phase4_repro
python -m scripts.verify_phase5_artifacts
```

For the completed collection, the collection command validates the saved prefix and returns without loading the GPU. It can append an incomplete valid prefix for the audited packet format using the same per-example seeds and original batch boundaries. The earliest saved Git IDs identify the Phase IV parent of a dirty development worktree. The Phase V code commits record the recovered implementation and audit changes. Each later aggregate links to dataset or checkpoint hashes where available.

Outstanding work before confirmatory execution includes multi-seed adapter training, adequately powered template-level regulation, a budget and prompt contract for the matched E03/E10 comparison, and a broader transfer test for FT02 review fields and policy abstention.
