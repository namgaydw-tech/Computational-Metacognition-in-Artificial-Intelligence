# Model-training and provenance record

The frozen model for the exact-source path is Qwen2.5-1.5B-Instruct at revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. Its checkpoint SHA-256 is `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`. The historical Ollama Q4_K_M collection is a contingency path. The 432-case exact NF4 reproduction uses the pinned Hugging Face checkpoint. [Upstream version](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306) · [Exact-source reproduction](../../results/phase6/phase5_reproduction.json)

| Stage | Runs and objectives | Configuration and recorded artifacts |
| --- | --- | --- |
| Phase IV GPU pilot | FT01 first-order and FT02 review, four steps each | [Pilot configuration](../../configs/qlora_pilot.yaml), [reproduction](phase4_reproduction.md), [training manifest](../../results/phase4/training_data_manifest.json), [run summaries](../../results/phase4/), [loss plot](../../results/phase4/qlora_losses.png) |
| Phase V development | FT01-V2 first-order, FT02-V2 review, FT03 joint, 24 steps each | [Launcher](../../scripts/run_phase5_training.ps1), [input manifest](../../results/phase5/training_manifest.json), [run summaries and scoring](../../results/phase5/), [loss plot](../../results/phase5/qlora_losses.png), [logs and resume contract](phase5_execution_state.md) |
| Phase VI seeded development replication | Three starts for each Phase V objective, 24 steps each, seeds 20261218, 20261219 and 20261220 | [Launcher](../../scripts/run_phase6_replication.ps1), [registry](../../results/phase6/run_registry.json), [log and checkpoint paths](phase6_execution_state.md), [paired scoring](../../results/phase6/paired_development.json) |

The [training entry point](../../scripts/train_qlora.py) records the run, source commit, model revision, settings, data hashes, seed, GPU, memory, steps, timing, train/validation metrics, updated tensors, and adapter reload comparison. Original logs and Trainer state reside at the linked local paths and retain warnings and failed attempts where recorded. Phase VI varied LoRA initialization and Trainer seed together and used the inherited validation schedule. Its nine registry entries record NVIDIA GeForce RTX 4050 Laptop GPU and bfloat16 compute. These are bounded development runs.

| Dataset or packet | Provenance and use |
| --- | --- |
| ProofWriter | AI2 ProofWriter V2020.12.3 ZIP, SHA-256 `bbc5694901e8306d0bd659aa1ad53ccfd02c201864f4b320ffa3777827d1fc26`. The historical audit covers OWA depth directories 0, 1, 2, 3 and 5 and records file digests. Official development is exposed. Training-to-calibration division binds whole theories. [Release audit](proofwriter_audit.md) · [Data policy](../../data/README.md) |
| Exact NF4 candidate packet | 432 distinct theory IDs in 144-case train, calibration and development splits. Separate inference, scoring and feature artifacts are hash-checked. [Collection](../../results/phase5/collection.json) · [Verifier](../../scripts/verify_phase5_artifacts.py) |
| Authored logical tasks | Generated fit/development cases are split by design family before lexical examples. The primary development replay contains 144 fit and 96 evaluation trajectories. [Trajectory code](../../scripts/phase6_trajectories.py) · [Data, outcome and target hashes](../../results/phase6/regulation.json) |
| Paired development packet | Shared archived candidates across reviewers and 144 development theories. Own/peer assessments are transfer diagnostics because error prevalence and difficulty change. [Packet hash and per-run details](../../results/phase6/paired_development.json) |

The public release predates Qwen2.5. Historical exact-hash overlap checks address project exposure and cannot rule out model pretraining exposure. Structural enrollment requires the independent custody pipeline. Raw papers, raw data, weights and private communications stay out of Git.
