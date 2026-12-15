"""Run a Direct RL rollout or an RSL-RL PPO training run."""

import argparse
import csv
import json
from datetime import datetime
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from franka_impedance.cfg.benchmark_training import select_training
from franka_impedance.cfg.physics import PHYSICS_SUBSTEPS
from isaaclab.app import add_launcher_args, launch_simulation
from isaaclab.sim import SimulationCfg
from isaaclab_newton.physics import NewtonCfg


def train(env, args):
    import torch
    from franka_impedance.rl.ppo import make_runner
    from rsl_rl.runners import OnPolicyRunner

    log_dir = (
        args.output_dir
        or Path(__file__).resolve().parents[1]
        / "logs"
        / "direct_grasp"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    ).resolve()
    log_dir.mkdir(parents=True)
    print(f"PPO output: {log_dir}")
    trace = []
    completed = 0
    logged_updates = 0

    class DirectRunner(OnPolicyRunner):
        def save(self, path, infos=None):
            nonlocal logged_updates
            target = Path(path)
            if target.name.startswith("model_"):
                updates = self.current_learning_iteration + 1 - completed
                if updates == logged_updates or (
                    updates % args.save_interval and updates != args.iterations
                ):
                    return
                batch_size = self.cfg["num_steps_per_env"]
                curve = torch.stack(trace).reshape(-1, batch_size, 3).mean(dim=1)
                if len(curve) != updates or not torch.isfinite(curve).all():
                    raise RuntimeError("Invalid PPO rollout metrics.")
                temporary_csv = log_dir / "training.csv.tmp"
                with temporary_csv.open("w", newline="", encoding="utf-8") as output:
                    writer = csv.writer(output)
                    writer.writerow(
                        (
                            "iteration",
                            "environment_steps",
                            "mean_step_reward",
                            "arm_action_saturation_fraction",
                            "gripper_action_saturation_fraction",
                        )
                    )
                    writer.writerows(
                        (i, (i - completed) * batch_size * env.num_envs, *metrics)
                        for i, metrics in enumerate(curve.tolist(), completed + 1)
                    )
                temporary_csv.replace(log_dir / "training.csv")
            # Publish a checkpoint only after serialization completes.
            temporary = target.with_suffix(".pt.tmp")
            super().save(str(temporary), infos)
            temporary.replace(target)
            if target.name.startswith("model_"):
                logged_updates = updates

    runner = make_runner(
        env,
        args.seed,
        args.iterations,
        1,  # Let DirectRunner select checkpoints by updates within this invocation.
        str(log_dir),
        trace,
        num_steps_per_env=128,
        gamma=0.9995,
        init_std=0.6,
        hidden_dims=(256, 128, 64),
        num_learning_epochs=5,
        num_mini_batches=4,
        runner_type=DirectRunner,
    )
    resume_sha256 = None
    if args.resume:
        source = args.resume.read_bytes()
        resume_sha256 = sha256(source).hexdigest()
        runner.load(BytesIO(source), map_location=env.device)
        completed = runner.current_learning_iteration + 1
        print(
            f"Resuming after {completed} completed updates from {args.resume}",
            flush=True,
        )
    (log_dir / "run_config.json").write_text(
        json.dumps(
            {
                "seed": env.cfg.seed,
                "num_envs": env.num_envs,
                "device": str(env.device),
                "iterations": args.iterations,
                "additional_iterations": args.iterations if args.resume else None,
                "completed_updates_at_start": completed,
                "save_interval": args.save_interval,
                "resume_checkpoint": str(args.resume) if args.resume else None,
                "resume_checkpoint_sha256": resume_sha256,
                "mass_range_kg": env.cfg.object_mass_range,
                "friction_range": env.cfg.object_friction_range,
                "physics_dt": env.cfg.sim.dt,
                "physics_substeps": env.cfg.sim.physics.num_substeps,
                "decimation": env.cfg.decimation,
                "episode_length_s": env.cfg.episode_length_s,
                "contact_reward": args.contact_reward,
                "controlled_benchmark": env.cfg.controlled_benchmark,
                "arm_effort_scale": env.cfg.arm_effort_scale,
                "joint_damping": env.cfg.joint_damping,
                "gravity_compensation": env.cfg.gravity_compensation,
                "gripper_active_braking": env.cfg.gripper_active_braking,
                "gripper_close_effort_n": env.cfg.gripper_close_effort_n,
                "num_steps_per_env": runner.cfg["num_steps_per_env"],
                "gamma": runner.cfg["algorithm"]["gamma"],
                "hidden_dims": runner.cfg["actor"]["hidden_dims"],
                "ppo_algorithm": runner.cfg["algorithm"],
                "actor": runner.cfg["actor"],
                "critic": runner.cfg["critic"],
                "optimizer_learning_rates": [
                    group["lr"] for group in runner.alg.optimizer.param_groups
                ],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    # A saved index denotes the last update that ran, even before the first update.
    runner.current_learning_iteration = completed - 1
    runner.save(str(log_dir / "initial.pt"))
    runner.current_learning_iteration = completed
    parameters = list(runner.alg.get_policy().parameters())
    before = [parameter.detach().clone() for parameter in parameters]
    runner.learn(num_learning_iterations=args.iterations)
    if (runner.current_learning_iteration + 1, logged_updates) != (
        completed + args.iterations,
        args.iterations,
    ):
        raise RuntimeError("PPO did not complete and log the requested updates.")
    assert all(torch.isfinite(parameter).all() for parameter in parameters)
    assert all(
        torch.isfinite(parameter).all() for parameter in runner.alg.critic.parameters()
    )
    assert any(
        not torch.equal(old, new) for old, new in zip(before, parameters, strict=True)
    )
    checkpoint = log_dir / "final.pt"
    runner.save(str(checkpoint))
    assert checkpoint.stat().st_size > 0
    print(f"PPO checkpoint: {checkpoint}")


def main():
    from franka_impedance.envs.object_properties import (
        NOMINAL_FRICTION,
        NOMINAL_MASS_KG,
        add_property_args,
        parse_property_ranges,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("rollout", "contact", "properties", "ppo"), default="rollout"
    )
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=1, help="PPO updates to run now.")
    parser.add_argument("--save-interval", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, help="New directory for PPO outputs.")
    parser.add_argument(
        "--resume", type=Path, help="Resume PPO from a completed update checkpoint."
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--contact-reward", action="store_true")
    parser.add_argument("--arm-effort-scale", type=float, default=0.25)
    parser.add_argument("--controlled-benchmark", action="store_true", help="Use the matched training preset in PPO mode and shared actuation in all modes.")
    parser.add_argument('--benchmark-max-updates', type=int, help='Stop after this many additional updates, preserving resumable benchmark progress.')
    parser.add_argument(
        "--benchmark-budget-multiplier", type=int, choices=(1, 2, 4),
        help="Cumulative Direct RL budget. Use --resume from the preceding benchmark budget for 2 or 4.",
    )
    parser.add_argument(
        "--benchmark-episode-horizon-s", type=float,
        help="Single-factor ablation: override Direct RL training episode horizon (s).",
    )
    parser.add_argument("--joint-damping", type=float, default=1.5)
    add_property_args(parser)
    add_launcher_args(parser)
    args = parser.parse_args()
    benchmark = select_training(parser, args, "direct_rl")
    if args.benchmark_max_updates is not None and (not benchmark or args.benchmark_max_updates < 1):
        parser.error('--benchmark-max-updates requires benchmark PPO mode and a positive count.')
    if benchmark:
        args.num_envs = benchmark.settings["num_envs"]
        env_kwargs = benchmark.environment_kwargs()
    else:
        mass_range, friction_range = parse_property_ranges(parser, args)
        env_kwargs = dict(
            controlled_benchmark=args.controlled_benchmark,
            seed=args.seed,
            episode_length_s={"rollout": 1.0, "ppo": 4.0}.get(args.mode, 12.0),
            arm_effort_scale=args.arm_effort_scale,
            joint_damping=args.joint_damping,
            object_mass_range=mass_range,
            object_friction_range=friction_range,
        )
    if not benchmark and (args.iterations < 1 or args.save_interval < 1):
        parser.error("Use positive iterations and a positive checkpoint interval.")
    if args.resume and (args.mode != "ppo" or not args.resume.is_file()):
        parser.error("--resume requires PPO mode and an existing checkpoint.")
    if args.resume:
        args.resume = args.resume.resolve()
    if args.output_dir and (args.mode != "ppo" or args.output_dir.exists()):
        parser.error("--output-dir requires PPO mode and a directory that does not exist.")
    if args.num_envs < (2 if args.mode == "rollout" else 1):
        parser.error(
            "Use at least two environments for rollout or one for other modes."
        )
    if (
        args.mode == "properties"
        and env_kwargs["object_mass_range"] == (NOMINAL_MASS_KG,) * 2
        and env_kwargs["object_friction_range"] == (NOMINAL_FRICTION,) * 2
    ):
        parser.error("Properties mode requires a nonnominal mass or friction range.")

    sim = SimulationCfg(
        dt=1.0 / (benchmark.physics["control_rate_hz"] if benchmark else 120.0),
        device=args.device,
        physics=NewtonCfg(
            num_substeps=benchmark.physics["substeps_per_control_step"] if benchmark else PHYSICS_SUBSTEPS
        ),
    )
    with launch_simulation(sim, args) as physics:
        if not isinstance(physics, NewtonCfg):
            raise RuntimeError("Direct grasp requires Newton.")
        sim.physics = physics
        from franka_impedance.cfg.grasp_scene_cfg import GraspSceneCfg
        from franka_impedance.envs.direct_rl_env import (
            ContactGraspSceneCfg,
            DirectGraspCfg,
            DirectGraspEnv,
        )

        if args.mode == "contact":
            from franka_impedance.testing.smoke_direct_rl import ContactProbeSceneCfg

            scene_type = ContactProbeSceneCfg
        elif benchmark or args.contact_reward:
            scene_type = ContactGraspSceneCfg
        else:
            scene_type = GraspSceneCfg
        cfg = DirectGraspCfg(
            sim=sim,
            scene=scene_type(num_envs=args.num_envs, env_spacing=2.0),
            **env_kwargs,
        )
        env = DirectGraspEnv(cfg)
        try:
            if benchmark:
                from franka_impedance.rl.benchmark import train_benchmark

                train_benchmark(env, benchmark, max_updates=args.benchmark_max_updates)
            elif args.mode == "ppo":
                train(env, args)
            else:
                from franka_impedance.testing.smoke_direct_rl import (
                    check_contacts,
                    check_properties,
                    check_rollout,
                )

                check = {
                    "contact": check_contacts,
                    "properties": check_properties,
                    "rollout": check_rollout,
                }[args.mode]
                check(env)
        finally:
            env.close()


if __name__ == "__main__":
    main()
