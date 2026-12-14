# HIVEX Baseline Results

Logs, test returns, figures and checkpoints of the two baselines of the HIVEX paper, trained with the
[hivex](https://github.com/hivex-research/hivex) repository on the
[hivex-environments](https://github.com/hivex-research/hivex-environments) players:

- **ML-Agents PPO** (`ml_agents/`): the ML-Agents trainer with PPO on every task and terrain level or layout pattern of the five environments, three training seeds per cell, plus the agent-count scalability runs, the coordination ablations and the held-out generalisation tests of the paper.
- **TorchRL multi-agent algorithms** (`torchrl/`): IPPO, MAPPO, HAPPO and, on the discrete-action environments, QMIX under one protocol on the same grid, three seeds per cell; Drone-Based Reforestation and Aerial Wildfire Suppression with vector observations and with the cameras.

Every trained policy is tested for ten episodes with learning switched off on a held-out seed. The per-agent return is the team return divided by the number of agents, so it is comparable across agent counts.

## Overview: ML-Agents PPO test results

Average test results of the ML-Agents PPO baseline per task and terrain level or layout pattern (cumulative reward and the environment-specific metrics; the paper's Figure 2):

<div align="center">
  <img src="docs/images/WindFarmControl_heatmaps.png" alt="Wind Farm Control" width="100%"/>
  <img src="docs/images/WildfireResourceManagement_heatmaps.png" alt="Wildfire Resource Management" width="100%"/>
  <img src="docs/images/DroneBasedReforestation_heatmaps.png" alt="Drone-Based Reforestation" width="100%"/>
  <img src="docs/images/OceanPlasticCollection_heatmaps.png" alt="Ocean Plastic Collection" width="100%"/>
  <img src="docs/images/AerialWildfireSuppression_heatmaps.png" alt="Aerial Wildfire Suppression" width="100%"/>
</div>

## Layout

```
results/<Environment>/
  ml_agents/
    plots/                              the paper's figures and LaTeX tables: heat maps, training and test
                                        curves per task and level, scalability, ablation and held-out tables
    scalars/<Experiment>_scalars.csv.gz every TensorBoard scalar of every run
                                        (experiment, phase, run, tag, step, value)
    <Experiment>_test_returns.csv       per test run: its parameters and the mean of every environment
                                        metric over the test episodes
    reference_returns*.jsonl            random, no-op and rule-based reference policies
  torchrl/
    vector/  or  camera/
      <algorithm>/train/<run>/          metrics.jsonl (training metrics and the evaluation return during
                                        training), done.json, best.json
      <algorithm>/test/<run>/           metrics.jsonl (the ten test episodes of the best checkpoint), done.json
      test_returns.csv                  per-agent test return of every task, level, algorithm and seed
    plots/vector/  or  plots/camera/
      <Experiment>_task_<t>_<name>.pdf  learning curves of one task: one panel per terrain level or
                                        layout pattern
```

The ML-Agents experiments of an environment are `<Environment>` (the task by level grid), `<Environment>_agent_count` (the scalability runs with 1 to 16 agents), `<Environment>_ablation` (the coordination ablations, one coupling switched off at a time) and `<Environment>_heldout` (the grid policies tested on terrain levels or patterns they were not trained on); Wildfire Resource Management also has `_reference`, the reference policies' test runs. The run names carry the parameters (`pattern_3_task_0_run_id_2`, `terrain_elevation_5_task_1_run_id_0`, `agent_count_12`, ...), and the test-returns CSVs list them as columns.

The TorchRL learning-curve figures show the evaluation return of the three training seeds during training (thin lines), their mean (thick line) and the test return of every seed's best checkpoint (hollow markers).

## Checkpoints

The checkpoints are too large for this repository and are shared as one archive per experiment:

- `ml_agents_<Experiment>_checkpoints.zip`: `Agent.onnx` (the exported policy), `Agent/checkpoint.pt` (the trainer state) and `configuration.yaml` of every training run.
- `torchrl_<Experiment>_<algorithm>_checkpoints.zip`: `policy.pt` (final) and `policy_best.pt` (best evaluation return) of every training run.

All archives are in the Hugging Face dataset [hivex-research/hivex-checkpoints](https://huggingface.co/datasets/hivex-research/hivex-checkpoints), with a manifest of the runs and files per archive.

## Reproducing the figures and tables

In the hivex repository: `tools/<env>/extract_scalars.py` dumps the TensorBoard scalars of the ML-Agents runs to a CSV and `tools/<env>/make_figures.py` draws the figures and writes the LaTeX tables from it; `tools/torchrl_tables.py` writes the TorchRL tables from the test logs; `tools/mlagents_results_export.py` and `tools/torchrl_results_export.py` produce the folders above.

## Archive: ICLR 2025 workshop version

`archive/iclr2025_workshop/` holds the result plots of the earlier version of the paper (ICLR 2025 Workshop on Tackling Climate Change with Machine Learning), trained on the 2024 versions of the environments. Its checkpoints and run logs are on Google Drive:

- Wind Farm Control: [Results](https://drive.google.com/drive/folders/1PtSoEQP938Flp71MLC6nUyeVN2ERckWq?usp=drive_link)
- Wildfire Resource Management: [Results](https://drive.google.com/drive/folders/1WHpKUqgS2fiOE_th8D5A3-0HKl2jun7D?usp=drive_link)
- Drone-Based Reforestation: [Results](https://drive.google.com/drive/folders/1EjgTa2SCqpCBcmgLkscflcvX8X8U4FV7?usp=drive_link)
- Ocean Plastic Collection: [Results](https://drive.google.com/drive/folders/1Okbds515W5JEo3ZXdMmJjJJyLsoUo_ZE?usp=drive_link)
- Aerial Wildfire Suppression: [Results](https://drive.google.com/drive/folders/1ZmBOROxylijbZxLcKppMy4y75BK45e2a?usp=drive_link)

The `tools/huggingface/` scripts and the dummy folders in the archive belong to that version's leaderboard submissions. The HIVEX leaderboard is offline while the environments are reworked and returns with the next release. The plots under `results/AerialWildfireSuppression/llm_mediated_guidance/` belong to the LLM-mediated guidance study, a separate publication.
