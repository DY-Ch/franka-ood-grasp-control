# Controlled benchmark execution

Use the pinned Isaac Lab environment from the main README. The validated local
interpreter is `C:\Users\user\IsaacLab\.venv\Scripts\python.exe` (Isaac Lab
24.1.2, Isaac Lab Newton 6.2.1, RSL-RL 5.4.1, PyTorch 2.11.0+cu128).
All commands below run from this repository; substitute that interpreter for
`python` when it is not the active environment. Newton needs access to the
official Isaac assets on first use.

## Protocol

`results/controlled_benchmark/config.json` is the source of truth. Training
still uses 64 environments, 128 steps per rollout, seed 42 and 300 updates
(2,457,600 transitions). The task reward and PPO configuration are shared.
Residual regularization is method-specific and uses the correction actually
applied before physics advanced the episode clock.

Evaluation uses seeds 123, 456 and 789, 32 environments and 32 episodes per
seed/condition. The 32-environment choice completes one episode per environment
and avoids eight sequential waves; all controllers use the same choice.
Each controller/condition therefore has 96 episodes. This is a new sample set;
do not pool it with archived four-environment evaluations.

| Condition | Mass [kg] | Friction | Held-out properties |
| --- | --- | --- | --- |
| nominal | 0.1–0.5 | 0.20–0.80 | None claimed |
| hard | 0.5–1.3 | 0.08–0.25 | None claimed |
| extreme | 0.8–1.6 | 0.05–0.18 | None claimed |
| held_out | 1.7–2.1 | 0.025–0.045 | Mass and friction |
| mass_shift | 1.7–2.1 | 0.06–0.22 | Mass only |
| friction_shift | 0.7–1.5 | 0.025–0.045 | Friction only |

The last three cases have strictly disjoint support on every property claimed
held-out. These are challenging extrapolation tests, not a guarantee that a
grasp is physically achievable under the common actuation limits.

## Training and resume

```powershell
python scripts/train_residual_rl.py --controlled-benchmark --viz none
```

Run directories are unique and printed at startup. `run_config.json` records
resolved settings, code revision and dirty status, package versions, reward
coefficients and parent checkpoint identity. `progress.json` identifies the
latest published checkpoint. Checkpoints are atomically published at updates
50/100/150/200/250/300 and named by cumulative transitions.

To stop after a bounded number of additional updates without changing the
training protocol, add `--benchmark-max-updates N`. This also saves a checkpoint
at the stopping update. Resume an interrupted Residual run with:

```powershell
python scripts/train_residual_rl.py --controlled-benchmark --resume PATH_TO_CHECKPOINT --viz none
```

Resume validates method, protocol fingerprint, saved iteration and cumulative
transition count. Actor, critic, their observation normalizers and Adam state
are restored. Physics episodes and rollout buffers restart; this is a training
continuation, not a bitwise replay of an uninterrupted simulation. Resumed
segments retain their own run ID and record the parent's SHA-256.

Direct training is excluded from this task. Its existing 1×/2×/4× path remains
available for a teammate: `train_direct_rl.py --mode ppo
--controlled-benchmark --benchmark-budget-multiplier 2 --resume CHECKPOINT` and
then multiplier 4. A continuation cannot skip the preceding completed budget.
Interrupted segments can resume within their current budget. The suite below
evaluates any supplied milestone checkpoints and never starts training.

## Unified evaluation and ablation

```powershell
# A-C without the excluded Direct training:
python scripts/eval_controlled_benchmark.py --controllers classical residual_on residual_off --residual-checkpoint RESIDUAL_CHECKPOINT

# Complete A, and evaluate all supplied D milestones when new Direct weights exist:
python scripts/eval_controlled_benchmark.py --direct-checkpoint DIRECT_1X DIRECT_2X DIRECT_4X --residual-checkpoint RESIDUAL_1X

# Sample-efficiency evaluations of intermediate Residual checkpoints:
python scripts/eval_controlled_benchmark.py --controllers residual_on --residual-checkpoint CHECKPOINT_50 CHECKPOINT_100 CHECKPOINT_150 CHECKPOINT_200 CHECKPOINT_250 CHECKPOINT_300 --allow-partial
```

Each invocation creates a unique suite directory. Use `--output NEW_DIRECTORY`
to select a destination, `--plan-only` to resolve jobs without simulation,
or `--resume-output EXISTING_SUITE` to finish missing jobs. A suite manifest
must still match the current protocol. `--conditions`, `--seeds`, `--episodes`
and `--num-envs` permit explicitly recorded smaller validation runs.

The default loader requires new controlled benchmark checkpoints and rejects
historical or mismatched-protocol weights. `--allow-partial` permits intermediate
budgets and labels the suite preliminary. It does not authorize legacy weights.
MLP dimensions are reconstructed from saved tensors, with benchmark PPO metadata
used when present. Both the 64/64 legacy network and 256/128/64 benchmark network
are supported by the standalone evaluators.

ON and OFF both load the same Residual checkpoint. OFF zeros the inference
action and disables the environment's correction gate. The classical prior,
caps, property draws and episode duration remain identical. Standalone
Classical is reported separately.

Wrapper setup resets are excluded: every measured rollout explicitly starts
the sampler at episode index zero. The suite checks actual mass/friction
against the canonical `(seed, environment, episode)` draws, checks exact pairing
across controllers and checkpoints, and verifies the checkpoint hash did not
change after planning. It exports JSON and CSV summaries only after all jobs
finish successfully. Completed job JSONs remain available after a failure.

## Measurements and validation

Every active 120 Hz control step, including the terminal step, is recorded
before auto-reset. Results contain per-episode outcomes, duration, task return,
sampled properties and IDs; checkpoint SHA-256 and training transitions; physics
settings, package versions and code provenance; and per-channel mean, mean
absolute, RMS, minimum and maximum for seven arm torque commands, the driven
finger effort and each finger's normal cube contact force. Counts are pooled
across seeds; force statistics are weighted by active control steps.

The effort values are the **post-clip commands sent to the actuator**, not
measured joint torques or the contact forces themselves. Inactive environments
after their quota do not contribute. Runtime capture verifies the common total
command envelope. Contact statistics are sensor magnitudes and remain separate.

```powershell
python -m unittest discover -s tests -v
```

The benchmark smoke-test script, detailed smoke outputs and temporary preflight
checkpoint runs were removed during repository cleanup after validation.
Regression tests and all formal training/evaluation records are retained.

One training seed is preliminary evidence about learning; three evaluation
seeds do not measure variation across training runs. Full three-controller
claims and experiment D still require fresh Direct benchmark checkpoints.

The existing property randomizer changes cube mass and surface friction while
retaining the authored inertia tensor. These runs test that shared simulator
parameterization; they do not model a density-consistent family of solid cubes.

## Archive and combine results

```powershell
python scripts/export_benchmark_run.py --run RUN_DIRECTORY --training-log outputs/residual-production.log --output NEW_ARCHIVE_DIRECTORY
python scripts/summarize_controlled_benchmark.py CLASSICAL_SUITE RESIDUAL_SUITE MILESTONE_SUITE --output NEW_COMBINED_DIRECTORY
```

The archive verifies every checkpoint's iteration, protocol identity, model
and optimizer finiteness, then copies the resolved configuration, progress,
checkpoint manifest and training curve. The CSV curve is extracted from rounded
PPO stdout values; a printed residual penalty of zero does not establish that
no correction was applied. Evaluation records the actual nonzero correction
step count and full-precision correction statistics.

The combined summary revalidates canonical samples, episode quotas, success
counts and exact checkpoint identities. `residual_ablation.json` reports both
successes, ON-only, OFF-only and neither for the paired final weights. Other
checkpoints remain separate rows keyed by SHA-256 and cumulative transitions.
`implementation.json` retains the Python source hashes captured with the results
and separately identifies the smoke-test source removed after collection.

The actual Isaac Lab checkout was verified at `e78aa3e21c2d10c0e74b4b28ff537d84f6544fbb`; its only dirty change was the supplied lockfile patch. The captured [runtime checkout diff](../results/controlled_benchmark/residual_rl/training_20261205/runtime_isaaclab.diff) is archived with the run.
