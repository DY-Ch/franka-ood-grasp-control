# Direct RL Training Distribution Ablation

This experiment compares the Original Direct RL checkpoint with two policies
continued from that same checkpoint under different cube mass and Newton
friction ranges.

## Training

| Policy | Training mass (kg) | Training friction | Additional PPO updates | Run files |
| --- | ---: | ---: | ---: | --- |
| Nominal Continued | 0.1–0.5 | 0.20–0.80 | 100 | [Configuration](training/nominal/run_config.json), [Training CSV](training/nominal/training.csv) |
| Challenge Continued | 0.7–1.5 | 0.06–0.22 | 100 | [Configuration](training/challenge/run_config.json), [Training CSV](training/challenge/training.csv) |

Both continuations started after 1,100 completed updates and used training
seed 42, 256 CUDA environments, and 128 steps per environment per PPO
rollout. Each added 3,276,800 environment steps. The run configurations
record the same PPO settings, contact-aware reward, 4 s training episode
limit, 120 Hz control rate, eight Newton substeps, arm effort scale of 0.5,
joint damping of 0.5, gravity compensation, and 35 N nominal closing effort
with active gripper braking disabled.

The [checkpoint manifest](checkpoints.json) records repository-relative paths,
verified SHA-256 hashes, file sizes, and saved iteration indices. The Original
weights are in the repository. The two continuation checkpoints are in the
local ignored `logs/` tree. The copied run and evaluation JSONs retain their
original machine-specific paths.

## Evaluation methodology

Each of the three policies ran on each tier at evaluation seeds 123, 456,
and 789. Each run completed 32 episodes across four parallel environments,
with eight episodes per environment and deterministic policy actions. The
logged mass and friction pairs match exactly across policies within each
seed and tier when joined by environment and episode index.

| Evaluation tier | Cube mass (kg) | Newton friction |
| --- | ---: | ---: |
| Nominal | 0.1–0.5 | 0.20–0.80 |
| Hard | 0.5–1.3 | 0.08–0.25 |
| Extreme | 0.8–1.6 | 0.05–0.18 |

The [Direct RL evaluator](../../scripts/eval_direct_rl.py) uses a 120 Hz
control rate and defaults to a 12 s evaluation timeout. The archived JSONs
record eight Newton substeps, an arm effort scale of 0.5, and joint damping
of 0.5. Geometric success requires the lowest cube corner to stay at least
10 cm above the table for 0.5 s. Contact-verified success also requires
normal cube contact above 0.5 N on each finger throughout that window.

## Per-seed results

Cells show **contact-verified / geometric** success counts out of 32
episodes. Each cell links to its evaluation JSON.

| Seed | Policy | Nominal | Hard | Extreme |
| --- | --- | ---: | ---: | ---: |
| 123 | Original | [32 / 32](evaluation/seed123/original_nominal.json) | [5 / 6](evaluation/seed123/original_hard.json) | [0 / 0](evaluation/seed123/original_extreme.json) |
| 123 | Nominal Continued | [27 / 27](evaluation/seed123/nominal_continued_nominal.json) | [2 / 2](evaluation/seed123/nominal_continued_hard.json) | [0 / 0](evaluation/seed123/nominal_continued_extreme.json) |
| 123 | Challenge Continued | [32 / 32](evaluation/seed123/challenge_continued_nominal.json) | [12 / 12](evaluation/seed123/challenge_continued_hard.json) | [7 / 7](evaluation/seed123/challenge_continued_extreme.json) |
| 456 | Original | [31 / 32](evaluation/seed456/original_nominal.json) | [2 / 2](evaluation/seed456/original_hard.json) | [0 / 0](evaluation/seed456/original_extreme.json) |
| 456 | Nominal Continued | [30 / 30](evaluation/seed456/nominal_continued_nominal.json) | [1 / 1](evaluation/seed456/nominal_continued_hard.json) | [0 / 0](evaluation/seed456/nominal_continued_extreme.json) |
| 456 | Challenge Continued | [28 / 31](evaluation/seed456/challenge_continued_nominal.json) | [17 / 17](evaluation/seed456/challenge_continued_hard.json) | [4 / 4](evaluation/seed456/challenge_continued_extreme.json) |
| 789 | Original | [30 / 31](evaluation/seed789/original_nominal.json) | [4 / 4](evaluation/seed789/original_hard.json) | [0 / 0](evaluation/seed789/original_extreme.json) |
| 789 | Nominal Continued | [29 / 29](evaluation/seed789/nominal_continued_nominal.json) | [1 / 1](evaluation/seed789/nominal_continued_hard.json) | [0 / 0](evaluation/seed789/nominal_continued_extreme.json) |
| 789 | Challenge Continued | [30 / 30](evaluation/seed789/challenge_continued_nominal.json) | [15 / 15](evaluation/seed789/challenge_continued_hard.json) | [3 / 3](evaluation/seed789/challenge_continued_extreme.json) |

## Pooled results

Cells show **contact-verified / geometric** success counts out of 96
episodes, summed over the three evaluation seeds.

| Policy | Nominal | Hard | Extreme |
| --- | ---: | ---: | ---: |
| Original | 93 / 95 | 11 / 12 | 0 / 0 |
| Nominal Continued | 86 / 86 | 4 / 4 | 0 / 0 |
| Challenge Continued | 90 / 93 | 44 / 44 | 14 / 14 |

Challenge Continued improved contact-verified success on Hard and Extreme
at all three seeds relative to both other policies. On the Nominal tier it
tied Original at seeds 123 and 789 and lost three successes at seed 456.
Nominal Continued recorded fewer Nominal and Hard successes than Original
at each seed. Both recorded zero Extreme successes throughout.

## Scientific limitations

- Each continuation used one training seed and one starting checkpoint.
  The three evaluation seeds vary the sampled episodes. The experiment
  leaves variability across training seeds and starting checkpoints unresolved.
- Both mass and friction ranges changed together. The comparison cannot
  isolate their individual effects. Challenge training overlaps the Hard and
  Extreme ranges, which limits claims about extrapolation to unseen properties.
- The JSONs give aggregate success rates and episode properties. They omit
  per-episode success labels, so a paired episode-level significance test
  cannot be reconstructed. The pooled results are descriptive.
- The results cover a simulated cube grasp-and-lift task. Performance on
  physical hardware, other objects, and other simulators remains untested.
