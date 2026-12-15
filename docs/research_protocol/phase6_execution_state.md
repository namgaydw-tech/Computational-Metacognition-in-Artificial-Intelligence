# Phase VI execution state

The Phase V reference is `fcd72d9` on `research/development`. Its adapters and recorded metrics are immutable. The three new seeds are 20261218, 20261219 and 20261220. Each validation-selected run retains its optimizer and RNG checkpoints at steps 8, 16 and 24 where saved by Trainer. Phase VI initializes LoRA using the declared seed before Trainer also sets its data-order seed. This is the intentional change from the historical run.

| Artifact | Local location |
| --- | --- |
| Phase V reproduction and verifier incident | `results/phase6/leakage_audit.json` and `data/processed/phase6_audit` |
| Training logs | `results/runs/phase6/<variant>-<seed>.log` |
| Adapter and resume checkpoints | `checkpoints/qwen-phase6/<variant>/<seed>` |
| Paired model inference | `results/runs/phase6/scores-<seed>` |
| Trajectory inputs, targets and action replays | `results/runs/phase6/trajectories` |

From the repository root, use one GPU process at a time. The runner skips verified completed runs and resumes eligible partial runs from the last saved checkpoint. Keep training inputs under `data/processed/phase5` intact. Trajectory training and development families are disjoint.

```powershell
$env:PYTHONPATH='src'
python -m scripts.verify_phase5_artifacts
python -m scripts.phase6_leakage_audit
pwsh -NoProfile -File scripts/run_phase6_replication.ps1
.\.venv-gpu\Scripts\python.exe -m scripts.phase6_score historical --shared-only
foreach($seed in 20261218,20261219,20261220){
    .\.venv-gpu\Scripts\python.exe -m scripts.phase6_score $seed
    if($LASTEXITCODE){ throw "Scoring failed for seed $seed." }
}
.\.venv-gpu\Scripts\python.exe -m scripts.phase6_trajectories
python -m scripts.phase6_regulation
python -m scripts.phase6_statistics
.\.venv-gpu\Scripts\python.exe -m scripts.phase6_reproduce_collection
python -m scripts.phase6_verify --require-all
```

The confirmatory partition remains sealed. Confirmatory authorization applies only to the proposed frozen protocol after readiness review.
