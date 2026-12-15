# Cartesian impedance with residual RL

The final residual policy adds bounded effort corrections to the fixed [Cartesian impedance grasp](../scripts/franka_impedance/controllers/cartesian_impedance.py). The classical controller plans the timed approach, descent, closure, lift, and hold from the settled cube pose. Corrections are gated off until the lift begins and remain enabled during the hold. A zero residual follows the Residual RL variant's fixed effort command, which uses a 17.5 N nominal closing effort.

The final training and evaluations used eight Newton physics substeps per 120 Hz control step. The shared effort interface adds model gravity compensation and applies finger joint-limit protection and actuator clipping. Those limits can reduce the applied gripper effort below the nominal setting.

## RL problem

- **Hidden episode properties.** The policy observes neither the sampled cube mass nor the Newton friction coefficient.
- **Observation (58 values).** The shared 46 robot/cube state values, a 3D hand-to-target position error in the robot-base frame, the fixed controller's eight clipped normalized actions, and normalized episode progress.
- **Action (8 values).** Seven arm corrections and one driven-finger correction, each clipped to `[-1, 1]`. A unit arm correction adds 1.5% of that joint's effort limit. A unit finger correction adds up to 52.5 N in either direction. The nominal maximum closing effort is 70 N before the finger-limit guard and actuator clamp.
- **Training reward.** The contact-aware task reward minus `0.002 * dt * mean(active_residual**2)` across the eight action channels. Evaluation reports task return as `mean_episode_return` and penalized return as `mean_learning_return`.
- **Termination.** Episodes end when the lowest cube corner stays at least 10 cm above the table for 0.5 seconds, or at the 12-second timeout. Contact-verified success also requires more than 0.5 N of normal cube contact on each finger throughout the hold window.

## Final training and results

The actor starts with zero deterministic correction. The recorded PPO run used
300 updates across 64 environments, 128 steps per environment per rollout,
seed 42, an initial exploration standard deviation of 0.3, and
`gamma=0.9995`. Training sampled 0.7–1.5 kg and friction 0.06–0.22.
[Training run configuration](../results/residual_lift_gated/run_config.json)

Residual RL achieved 32/32 on both success measures in Nominal, Hard, and
Extreme at seed 123. The Hard and Extreme rows use archived, sample-matched
metrics that reference a historical checkpoint path. The JSONs omit checkpoint
hashes, so the identity of those weights relative to the checkpoint used for
Nominal and the ablation remains unverified. [Unified Evaluation and metrics](../results/README.md#unified-evaluation)

Residual RL also achieved 16/16 on both measures in the matched Extreme
ablation. Classical Impedance reached the same ceiling at both 35 N and
70 N nominal closing effort, leaving no measured success-rate gain from the
learned correction. The ablation metrics do not record applied-effort traces.
[Gripper Force Ablation](../results/README.md#gripper-force-ablation)

## Run from the pinned Isaac Lab checkout

Replace `{project root}` with this repository's absolute path. To train with
the recorded settings:

```powershell
uv run --locked python "{project root}\scripts\train_residual_rl.py" --num-envs 64 --iterations 300 --seed 42 --mass-range 0.7 1.5 --friction-range 0.06 0.22 --residual-arm-scale 0.015 --residual-finger-effort 52.5 --residual-cost 0.002 --viz none
```

Training writes `initial.pt`, `final.pt`, periodic checkpoints, a
configuration JSON, and a training CSV under `logs/residual_grasp/`.
Supply `--resume {checkpoint}` to continue a run. Use the committed
checkpoint and explicit residual scales in the [evaluation commands](../results/README.md#unified-evaluation-commands).

## Historical integration checks

The seed-42 [zero-residual run](../results/zero_residual_challenge_seed42_16episodes.json) and [fixed challenge baseline](../results/cartesian_impedance_challenge_seed42_16episodes.json) used the same sampled properties. Both achieved 13/16 contact-verified successes. Mean task return was 0.544281 for zero residual and 0.540941 for the fixed baseline. Mean episode lengths were 825.44 and 824.94 steps, respectively. The action composition has a zero-residual equality unit test. The run artifacts do not establish stepwise equality or record the Newton substep count.

An early one-update PPO smoke run completed 512 environment steps, saved a loadable checkpoint, and achieved 2/4 in a deterministic evaluation.
