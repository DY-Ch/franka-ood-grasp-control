# Franka grasp-and-lift project

The [project proposal](docs/proposal.md) describes the goal and the three
controller variants: Cartesian impedance, direct RL, and impedance with an RL
residual.

## Controlled benchmark (Experiments A-D and 4s horizon ablation)

The shared-authority protocol, runtime checks, full three-method evaluations
(Classical, Residual ON/OFF, and Direct RL 1x/2x/4x), and the single-factor
Direct RL `4s` training horizon ablation are documented in the
[execution guide](docs/controlled_benchmark_execution.md),
[benchmark README](results/controlled_benchmark/README.md),
[all-method summary CSV](results/controlled_benchmark/summary_all_methods_20261207/summary.csv),
and [execution status](results/controlled_benchmark/execution_status.json).

All controllers share identical actuation limits (35 N nominal gripper / 50%
total arm torque envelope), paired canonical object-property draws, and the
canonical 12 s evaluation horizon (96 episodes per condition across seeds
123/456/789; contact-verified and geometric success counts matched identically).

| Condition | Classical (35 N) | Residual OFF (1x) | Residual ON (1x) | Direct RL 12s (1x / 2x / 4x) | Direct RL 4s Ablation (1x) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 96/96 | 96/96 | 96/96 | 0/96 | 0/96 |
| Hard | 96/96 | 96/96 | 96/96 | 0/96 | 0/96 |
| Extreme | 77/96 | 77/96 | 64/96 | 0/96 | 0/96 |
| Held-out (both) | 0/96 | 0/96 | 0/96 | 0/96 | 0/96 |
| Mass shift | 0/96 | 0/96 | 0/96 | 0/96 | 0/96 |
| Friction shift | 96/96 | 96/96 | 75/96 | 0/96 | 0/96 |

- **Classical vs. Residual (Experiments A-C):** Under equalized 35 N / 50% arm
  torque limits, learned residual corrections at the predeclared 300-update
  endpoint reduced success on Extreme (`77/96 -> 64/96`) and Friction shift
  (`96/96 -> 75/96`) relative to Classical and same-checkpoint Residual OFF.
  Heavy OOD payloads (`1.7-2.1 kg` in Mass shift and Held-out) yield `0/96`
  across all controllers.
- **Direct RL 1x / 2x / 4x and 4s ablation (Experiment D):** Model-free Direct
  RL achieved `0/96` across all canonical budgets (`2.46M` / `4.92M` / `9.83M`
  transitions) and under the `4s` training horizon ablation (3x more resets).
  Diagnostics show positive (opening) mean finger effort across all variants,
  indicating a closure-and-lifting exploration bottleneck under the shared
  minimal reward; extending `12s` training to `4x` causes critic divergence
  (`value_loss = 7.29`) and joint-2 torque saturation (`~40.5 Nm`).
- **Totals and tests:** 198 canonical evaluation jobs (6,336 episodes) plus 18
  horizon-ablation jobs (576 episodes) = 216 jobs (6,912 episodes total). All
  28 simulator-free unit/regression tests pass via
  `python -m unittest discover -s tests -v`.

The sections below retain earlier pre-benchmark evaluations and targeted
ablations for provenance.

## Historical and Ablation Results

### Unified Evaluation (Pre-benchmark)

The three controllers were evaluated at 120 Hz with eight Newton substeps,
a 12-second timeout, seed 123, and 32 episodes per tier across four parallel
environments. The saved runs use identical mass and friction pairs within
each tier. Cells show **contact-verified / geometric** success rates.

| Controller | Nominal (32 episodes) | Hard (32 episodes) | Extreme (32 episodes) |
| --- | ---: | ---: | ---: |
| Classical Impedance, 35 N nominal | 100% / 100% | 100% / 100% | 100% / 100% |
| Direct RL | 96.875% / 100% | 12.5% / 12.5% | 0% / 0% |
| Residual RL, up to 70 N nominal | 100% / 100% | 100% / 100% | 100% / 100% |

The Residual RL Hard and Extreme entries use sample-matched archived JSONs
that reference a historical checkpoint path.

### Direct RL Training Distribution Ablation

Contact-verified successes pooled across three evaluation seeds, with 96
episodes per policy and tier.

| Policy | Nominal | Hard | Extreme |
| --- | ---: | ---: | ---: |
| Original | 93/96 | 11/96 | 0/96 |
| Nominal Continued | 86/96 | 4/96 | 0/96 |
| Challenge Continued | 90/96 | 44/96 | 14/96 |

Challenge Continued improved on Original on Hard and Extreme at all three
evaluation seeds. Each continuation used one training seed.
[Per-seed results and archive](results/training_distribution_ablation/README.md)

### Gripper Force Ablation

The Extreme ablation used the same control rate, substeps, timeout, and seed,
with one episode in each of 16 parallel environments. All three runs used
the same mass and friction pairs.

| Controller | Contact-verified success | Geometric success | Mean episode steps |
| --- | ---: | ---: | ---: |
| Classical Impedance, 35 N nominal | 16/16 (100%) | 16/16 (100%) | 687.75 |
| Classical Impedance, 70 N nominal | 16/16 (100%) | 16/16 (100%) | 685.875 |
| Residual RL, up to 70 N nominal | 16/16 (100%) | 16/16 (100%) | 685.25 |

Classical 35 N already reached the success ceiling on these samples. The
test therefore provides no evidence of a success-rate gain from either the
70 N setting or learned residual corrections. Finger joint-limit protection
and actuator clipping can reduce the applied effort below the nominal setting.

### Historical Classical evaluations

The archived seed-123 evaluations reported 13/16 on Hard and 10/16 on
Extreme for both success measures. The Extreme ablation reused the same 16
mass and friction pairs and reached 16/16 at 35 N. The code revision,
nominal closing effort, and other runtime details behind the archived
outcomes remain unresolved. [Historical results and provenance](results/README.md#historical-classical-results)

## Setup (Windows)

Use Isaac Lab commit `e78aa3e21c2d10c0e74b4b28ff537d84f6544fbb` with the
[lockfile patch](setup/isaaclab-uv-lock.patch). Install an NVIDIA driver, Git,
and `uv`. For sibling checkouts:

```powershell
git clone https://github.com/vincent8264/franka_impedance.git franka_impedance
git clone https://github.com/isaac-sim/IsaacLab.git IsaacLab
cd IsaacLab
git checkout e78aa3e21c2d10c0e74b4b28ff537d84f6544fbb
git apply ..\franka_impedance\setup\isaaclab-uv-lock.patch
uv sync --locked
uv run --locked isaaclab zero_agent --task Isaac-Lift-Franka --num_envs 1 --max_steps 1 --viz none
```

For RL training dependencies: `uv sync --locked --extra rsl-rl`.

## Run the project scene

Run the project scripts from the Isaac Lab checkout so `uv` uses its environment.
In the commands below, replace `{project root}` with the absolute path to this
repository (for example, `C:\path\to\franka_impedance`).

```powershell
uv run --locked python "{project root}\scripts\run_grasp_scene.py" --viz newton_gl
uv run --locked python "{project root}\scripts\run_grasp_scene.py" --viz none --max_steps 240
```

The runner supports `--gripper-effort`, `--episode-seconds`, and
`--max-episodes`. Episodes default to 12 seconds; success means the cuboid
stays 10 cm above the table for 0.5 seconds. This scene runner uses a posture
hold for inspection.

## Direct RL smoke tests

From the pinned Isaac Lab checkout:

```powershell
uv run --locked python "{project root}\scripts\train_direct_rl.py" --mode rollout --num-envs 2 --viz none
uv run --locked python "{project root}\scripts\train_direct_rl.py" --mode contact --num-envs 1 --viz none
uv run --locked python "{project root}\scripts\train_direct_rl.py" --mode ppo --num-envs 4 --iterations 1 --contact-reward --viz none
```

Direct RL uses direct joint-torque PPO with model gravity feedforward and
joint-velocity damping. The policy reads the shared 46-element observation
and supplies eight actions in `[-1, 1]` at 120 Hz. The environment scales the
seven arm actions by a configurable fraction of each joint's effort limit,
adds gravity feedforward, and subtracts velocity-proportional damping. The
shared effort interface clips the resulting torque to the joint effort
limits. The eighth action commands the driven finger, with nominal
full-action efforts of +20 N to open and -35 N to close. Finger joint-limit
protection can reduce the nominal effort before the actuator effort clamp.

Evidence from the archived Direct RL evaluation supports gravity feedforward
being enabled. The archived artifacts do not fully verify the gravity
setting used in historical training. See the [archived results](results/README.md).

The authored cube is 0.2 kg with friction 0.5; episode resets randomize both
properties by default as described below. The rollout test shortens the episode
to one second to exercise timeout and automatic resets. Its success test moves
the cube to a scripted height to exercise the shared 0.5-second clearance check.

The contact test uses scripted cube and table placements to check Newton's
filtered normal forces. With `--contact-reward`, lift shaping requires
simultaneous cube contact on both fingers, and the completion bonus requires
that contact throughout the 0.5-second clearance window. The shared geometric
success flag is still used for termination. Without the flag, the reward uses
temporary height-only lift and completion terms for smoke testing. PPO logs
and checkpoints go under `logs/direct_grasp/`.

## Object-property variation

The scene, Direct RL trainer, and both evaluators accept `--mass-range MIN MAX`
(kg) and `--friction-range MIN MAX` (Newton's single friction coefficient).
Defaults are `0.1 0.5` kg and `0.2 0.8`, so randomization is enabled. Each
environment samples one mass and one coefficient at every episode reset. A
given seed, environment index, and episode number always produce the same
pair, regardless of when other environments reset. The sampled properties are
not added to the 46-element policy observation. Both evaluators record the
ranges, seed, and each completed episode's sampled values in their JSON metrics.

Train with contact reward and evaluate both baselines over the default
distribution and seed:

```powershell
uv run --locked python "{project root}\scripts\train_direct_rl.py" --mode ppo --contact-reward --viz none
uv run --locked python "{project root}\scripts\eval_direct_rl.py" --checkpoint "{checkpoint}" --episodes 16 --seed 42 --viz none
uv run --locked python "{project root}\scripts\eval_cartesian_impedance.py" --episodes 16 --seed 42 --viz none
```

Newton uses one friction value rather than separate static and dynamic values.
The default ranges are initial robustness settings, not tuned training settings.
Pass `--mass-range 0.2 0.2 --friction-range 0.5 0.5` to reproduce nominal
conditions. The scripted physics validation and gripper diagnostics set these
nominal values explicitly. Use `--mode properties --num-envs 2` to check the
default mass and friction readback from Newton after a partial reset.

## Cartesian impedance baseline

The fixed baseline uses the same Newton scene, task state, effort limits,
120 Hz control rate, and success checks as Direct RL. The scene uses eight
physics substeps per control step and produces the 46-element policy
observation. The classical controller also uses the robot's model Jacobian to
turn a Cartesian wrench into torques.
It settles the cube for 36 steps, then approaches, descends, closes, lifts, and
holds on a timed trajectory planned once from the settled cube position. A
Cartesian spring and damper produces arm torques through the hand Jacobian.
The shared environment adds model gravity compensation. The standalone
evaluator defaults to +20 N to open the gripper and -35 N to close it before
finger joint-limit protection. The 35 N nominal maximum closing effort can
be reduced near the finger joint limits. The effort sent to the actuator
reflects both that protection and the final actuator effort clamp. The
gains and timing come from the nominal scripted physics validation and
are not adjusted in response to object mass or friction.

From the pinned Isaac Lab checkout, use `--gripper-close-effort 70` to select
the ablation setting.

```powershell
uv run --locked python "{project root}\scripts\eval_cartesian_impedance.py" --episodes 16 --num-envs 4 --seed 42 --metrics "{project root}\logs\impedance\nominal.json" --viz none
```

For one episode of step-level diagnostics, use `--episodes 1 --num-envs 1
--diagnostics "{project root}\logs\impedance\nominal.csv"`. The evaluation
prints the same success, return, and action-saturation metrics as the Direct RL
evaluator. In the historical seed-42 evaluations, the fixed controller
achieved 16/16 under the default property ranges and 13/16 contact-verified
success under the heavier, lower-friction challenge range (0.5-1.3 kg,
0.08-0.25 friction). The challenge JSON does not identify the code revision
or record the substep count and nominal closing effort. [Historical challenge JSON](results/cartesian_impedance_challenge_seed42_16episodes.json)

## Impedance with residual RL

The residual policy observes the shared robot/cube state plus the fixed
controller's target error, current action, and episode progress. It learns
small arm and finger effort corrections while the shared environment keeps
the same grasp reward, object-property sampling, and success checks. Training
and evaluation entry points are `scripts/train_residual_rl.py` and
`scripts/eval_residual_rl.py`. The [residual RL guide](docs/residual_rl.md)
describes the trained policy's lift-phase gating, action scales, and results.

## Entry points

- [run_grasp_scene.py](scripts/run_grasp_scene.py): launch and step the scene.
- [train_direct_rl.py](scripts/train_direct_rl.py): Direct RL rollout, contact probes, and PPO training (including `--controlled-benchmark` and `--benchmark-episode-horizon-s`).
- [eval_direct_rl.py](scripts/eval_direct_rl.py): evaluate a saved Direct RL policy.
- [eval_cartesian_impedance.py](scripts/eval_cartesian_impedance.py): baseline evaluation and diagnostics.
- [train_residual_rl.py](scripts/train_residual_rl.py) and [eval_residual_rl.py](scripts/eval_residual_rl.py): residual PPO training and evaluation.
- [export_benchmark_run.py](scripts/export_benchmark_run.py): archive training curves, configs, and SHA-256 checkpoint manifests.
- [plot_controlled_benchmark_figures.py](scripts/plot_controlled_benchmark_figures.py): regenerate publication-ready PNG and PDF benchmark figures.
- [validate_grasp_physics.py](scripts/validate_grasp_physics.py): scripted nominal grasp validation with measured applied effort.
- [diagnose_grasp_handoff.py](scripts/diagnose_grasp_handoff.py) and [diagnose_gripper_limits.py](scripts/diagnose_gripper_limits.py): specialized diagnostics.

Reusable code lives in [scripts/franka_impedance](scripts/franka_impedance):
`cfg` holds the scene, `controllers` the effort and grasp controllers,
`envs` the shared task and Direct RL environment, `rl` the PPO runner,
`diagnostics` the recorders, and `testing` the smoke fixtures. This follows
Isaac Lab's separation of runnable scripts and task modules while keeping the
package importable when scripts are run by path, without an installation step.

Run all 28 simulator-free regression tests from the repository root:

```powershell
python -m unittest discover -s tests -v
```
