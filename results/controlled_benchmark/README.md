# ECE 276C Controlled Benchmark

Completed across December 5?9, 2026: the shared-authority implementation, 28 simulator-free regression tests, real Newton smoke tests, checkpoint/resume verification, full three-method evaluations (Experiments A?C: Classical, Residual ON/OFF, and Direct RL), cumulative Direct RL budget continuations (Experiment D: 1x/2x/4x), and a single-factor Direct RL training horizon ablation (`12s -> 4s`).

The [runtime environment](runtime_environment.json), [protocol](config.json), [execution guide](../../docs/controlled_benchmark_execution.md), [execution status](execution_status.json), and [source hashes](implementation.json) describe the reproducible setup. Historical results elsewhere in `results/` are separate experiments.

## Final three-method comparison (Experiments A?D)

Each success measure has 96 episodes per condition (seeds 123/456/789, 32 environments and 32 episodes per seed). All rows use paired canonical property draws, the common 35 N gripper / 50% total arm torque command envelope, and the canonical 12 s evaluation horizon. Contact-verified and geometric success counts matched identically across every row below.

| Condition | Classical (35 N) | Residual OFF (1x) | Residual ON (1x) | Direct RL 12s (1x / 2x / 4x) | Direct RL 4s Ablation (1x) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 96/96 | 96/96 | 96/96 | 0/96 | 0/96 |
| Hard | 96/96 | 96/96 | 96/96 | 0/96 | 0/96 |
| Extreme | 77/96 | 77/96 | 64/96 | 0/96 | 0/96 |
| Held-out (both) | 0/96 | 0/96 | 0/96 | 0/96 | 0/96 |
| Mass shift | 0/96 | 0/96 | 0/96 | 0/96 | 0/96 |
| Friction shift | 96/96 | 96/96 | 75/96 | 0/96 | 0/96 |

- **Classical vs. Residual (Experiments A?C):** The final Residual checkpoint is fixed at the predeclared 300-update endpoint. Under equalized actuation limits (35 N / 50% arm torque), learned corrections reduced contact-verified success on Extreme (`77/96 -> 64/96`) and Friction shift (`96/96 -> 75/96`) relative to Classical and same-checkpoint Residual OFF. Heavy OOD payloads (`1.7?2.1 kg` in Mass shift and Held-out) yield `0/96` across all controllers, whereas pure low-friction shifts (`mu = 0.025?0.045`) remain `96/96` for Classical and Residual OFF. One training seed limits claims about learning variability.
- **Direct RL 1x / 2x / 4x (Experiments A & D):** Under the shared minimal task reward, zero extra joint damping, and hard training distribution (`0.7?1.5 kg`, `mu = 0.06?0.22`), model-free Direct RL achieved `0/96` across all six conditions at `1x` (2.46M), `2x` (4.92M), and `4x` (9.83M transitions).

Combined three-method artifacts: [all-method summary JSON](summary_all_methods_20261207/summary.json), [CSV](summary_all_methods_20261207/summary.csv), [paired ON/OFF outcomes](summary_all_methods_20261207/residual_ablation.json), and [source index](summary_all_methods_20261207/sources.json). Earlier Classical/Residual-only archives remain intact in [primary_summary_20261205/summary.json](primary_summary_20261205/summary.json) and [summary_20261205/summary.csv](summary_20261205/summary.csv).

## Sample efficiency and Residual RL training archive

Fresh seed-42 Residual training completed 300 PPO updates and 2,457,600 environment transitions with 64 environments and 128 steps per rollout. Six finite checkpoints were saved at common 50-update intervals; no checkpoint was selected using evaluation success. All six checkpoints ran the same six conditions and three evaluation seeds.

| Updates | Transitions | Nominal | Hard | Extreme | Held-out | Mass shift | Friction shift |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | 409,600 | 96/96 | 96/96 | 70/96 | 0/96 | 0/96 | 83/96 |
| 100 | 819,200 | 96/96 | 96/96 | 66/96 | 0/96 | 0/96 | 80/96 |
| 150 | 1,228,800 | 96/96 | 88/96 | 50/96 | 0/96 | 0/96 | 62/96 |
| 200 | 1,638,400 | 96/96 | 96/96 | 65/96 | 0/96 | 0/96 | 75/96 |
| 250 | 2,048,000 | 96/96 | 96/96 | 75/96 | 0/96 | 0/96 | 90/96 |
| 300 | 2,457,600 | 96/96 | 96/96 | 64/96 | 0/96 | 0/96 | 75/96 |

[Training configuration](residual_rl/training_20261205/run_config.json), [curve](residual_rl/training_20261205/training.csv), [progress](residual_rl/training_20261205/progress.json), and [checkpoint SHA-256 manifest](residual_rl/training_20261205/checkpoints.json) are archived.

## Direct RL extended budgets (Experiment D) and 4s training horizon ablation

To test whether Direct RL's `0/96` outcome stemmed from insufficient optimization budget or overly long `12s` training episodes (only ~1,707 resets per `1x` budget), we trained canonical `1x -> 2x -> 4x` continuations plus a single-factor `4s` training horizon ablation (`--benchmark-episode-horizon-s 4.0`, ~5,120 resets per `1x` budget, keeping reward, 35 N / 50% limits, PPO settings, and training distribution unchanged, evaluated on the canonical `12s` protocol via `--direct-training-episode-horizon-s 4.0`).

| Direct RL Variant | Horizon (Train / Eval) | Updates (Transitions) | Final `task_reward` | Final `value_loss` | Eval `driven_finger` Mean (N) | Eval Left Contact Mean / Max (N) | Eval Joint 2 `|tau|` Mean (Nm) | 12s Eval Success |
| --- | :---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| 12s Canonical `1x` | 12 s / 12 s | 300 (2,457,600) | 0.1169 | 0.49 | `+0.57` to `+1.37` | 0.016?0.085 / 45?357 | 11.0?15.8 | 0/96 |
| 12s Canonical `2x` | 12 s / 12 s | 600 (4,915,200) | 0.2522 | 2.77 | `+7.36` to `+11.33` | 0.181?1.128 / 58?203 | 14.4?18.4 | 0/96 |
| 12s Canonical `4x` | 12 s / 12 s | 1,200 (9,830,400) | 0.1004 | 7.29 | `+0.41` to `+0.45` | 0.000 / 0.0 | 40.5 (collapse) | 0/96 |
| 4s Ablation `1x` | 4 s / 12 s | 300 (2,457,600) | 0.2368 | 6.19 | `+1.33` to `+1.53` | 0.177?0.234 / 49?107 | ? | 0/96 |

- **Behavioral diagnosis (closure-and-lifting bottleneck):** Unlike Classical impedance closing (`driven_finger_n_mean` around `-14.5` to `-15.3 N`), every Direct RL policy maintained positive (opening) mean finger effort across all conditions. Policies at `12s 1x/2x` and `4s 1x` reached and contacted the cube to collect approach reward but timed out at full horizon (`1440` or `480` steps) without learning coordinated gripper closure and lifting.
- **4x policy collapse:** Extending `12s` training to `4x` (9.83M transitions) caused PPO critic value loss to diverge (`7.29`), arm Joint 2 effort to saturate near the 50% ceiling (`~40.5 Nm` vs. `43.5 Nm` cap), and cube contact to drop to `0.0 N` across all 576 evaluation episodes.
- **4s horizon ablation takeaway:** Tripling reset frequency doubled `1x` reaching/contact reward (`0.1169 -> 0.2368`, matching `12s 2x` in half the transitions) and produced steadier contact forces (`0.177?0.234 N`, max `49?107 N`), yet still yielded `0/96` with open fingers and elevated critic loss (`6.19`). This rules out episode duration alone as the root cause.

Archived Direct RL records:
- Canonical `1x`: [config](direct_rl/training_1x_20261207/run_config.json), [curve](direct_rl/training_1x_20261207/training.csv), [progress](direct_rl/training_1x_20261207/progress.json), [checkpoints](direct_rl/training_1x_20261207/checkpoints.json)
- Canonical `2x`: [config](extended_training/training_2x_20261207/run_config.json), [curve](extended_training/training_2x_20261207/training.csv), [progress](extended_training/training_2x_20261207/progress.json), [checkpoints](extended_training/training_2x_20261207/checkpoints.json)
- Canonical `4x`: [config](extended_training/training_4x_20261207/run_config.json), [curve](extended_training/training_4x_20261207/training.csv), [progress](extended_training/training_4x_20261207/progress.json), [checkpoints](extended_training/training_4x_20261207/checkpoints.json)
- Canonical `1x/2x/4x` evaluation: [summary CSV](evaluations/direct_20261207/summary.csv), [summary JSON](evaluations/direct_20261207/summary.json)
- `4s` horizon ablation `1x`: [config](direct_rl/training_horizon4s_1x_20261209/run_config.json), [curve](direct_rl/training_horizon4s_1x_20261209/training.csv), [checkpoints](direct_rl/training_horizon4s_1x_20261209/checkpoints.json), [12s evaluation CSV](evaluations/direct_horizon4s_1x_20261209/summary.csv)

Model `.pt` files remain in the local ignored `*/runs/` directories and must be copied separately when sharing weights.

## Evaluation totals

- **Canonical 12s benchmark:** **198** formal evaluation jobs and **6,336** episodes in total ? 2,304 primary comparison episodes (Classical, Residual ON, Residual OFF, Direct RL `1x`), 2,880 intermediate Residual milestone episodes (`50`?`250` updates), and 1,152 extended Direct RL episodes (`2x` and `4x`).
- **Single-factor `4s` training horizon ablation (evaluated on canonical 12s protocol):** **18** evaluation jobs and **576** episodes.
- **Combined total:** **216** evaluation jobs and **6,912** episodes. Small preflight runs are excluded.

## Verification and limits

- All 28 unit/regression tests pass (`python -m unittest discover -s tests -v`), including after updating `scripts/export_benchmark_run.py` for Direct RL logs and adding opt-in horizon-ablation flags (`--benchmark-episode-horizon-s`, `--direct-training-episode-horizon-s`). Three control paths passed 1,500-step Newton smoke tests with resets, property readback, finite observations/rewards, and final command caps.
- Protocol integrity is enforced via SHA-256 hashing: all canonical Residual and Direct RL (`1x`/`2x`/`4x`) runs share `protocol_sha256 = 7b2da4c6b37e450fdc84868564323e9f763c98e10c628b1563cfa1759dd4a2d4`; the `4s` training horizon ablation is cryptographically isolated under `58ec78880ccf88b2a93596c05ba206281e27617e155b4ad0e99b625cd1f60704` without modifying `config.json`.
- Real resume verification confirmed exact actor, critic, optimizer, and observation normalizer restoration; Direct RL `1x -> 2x -> 4x` ran as genuine cumulative continuations from prior milestone checkpoints.
- Both ON and OFF loaded the identical final Residual checkpoint. Every recorded pre-reset OFF correction is zero; ON has 299,287 nonzero correction steps. Active control-step sampling counts match the sum of episode lengths, including terminal steps, and inactive environments do not contribute.
- Command statistics describe post-clip actuator targets, not measured joint torques. Per-finger normal cube contact forces are reported separately. Statistics are weighted by active control steps.
- The held-out mass/friction supports are both disjoint from training. Separate single-property shifts are labeled explicitly. Nominal/Hard/Extreme are not jointly held-out.
- The existing randomizer retains the authored inertia tensor while varying mass and friction; results apply to that shared simulator parameterization. Other object shapes and physical hardware remain outside this experiment.
