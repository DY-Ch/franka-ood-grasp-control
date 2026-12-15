"""Run one controlled benchmark evaluation job (normally called by the suite)."""

import argparse
import json
from pathlib import Path


def main():
    from isaaclab.app import add_launcher_args, launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--job", type=Path)
    source.add_argument(
        "--batch", type=Path, help="List of job/metrics paths; reuse one Newton scene."
    )
    parser.add_argument("--metrics", type=Path)
    add_launcher_args(parser)
    args = parser.parse_args()
    if args.job and not args.metrics:
        parser.error("--job requires --metrics.")
    entries = (
        json.loads(args.batch.read_text(encoding="utf-8"))
        if args.batch
        else [dict(job=str(args.job), metrics=str(args.metrics))]
    )
    job = json.loads(Path(entries[0]["job"]).read_text(encoding="utf-8"))
    sim = SimulationCfg(
        dt=1 / 120, device=args.device, physics=NewtonCfg(num_substeps=8)
    )
    with launch_simulation(sim, args) as physics:
        if not isinstance(physics, NewtonCfg):
            raise RuntimeError("Controlled benchmark requires Newton.")
        sim.physics = physics
        from franka_impedance.envs.direct_rl_env import (
            ContactGraspSceneCfg,
            DirectGraspCfg,
            DirectGraspEnv,
        )
        from franka_impedance.envs.residual_rl_env import (
            ResidualGraspCfg,
            ResidualGraspEnv,
        )
        from franka_impedance.rl.evaluation import evaluate, write_result

        residual = job["controller"].startswith("residual")
        cfg_type, env_type = (
            (ResidualGraspCfg, ResidualGraspEnv)
            if residual
            else (DirectGraspCfg, DirectGraspEnv)
        )
        kwargs = dict(
            controlled_benchmark=True,
            training_reward_profile="vertical_grasp",
            scene=ContactGraspSceneCfg(num_envs=job["num_envs"], env_spacing=2.0),
            seed=job["seed"],
            episode_length_s=job["episode_seconds"],
            object_mass_range=tuple(job["mass_range_kg"]),
            object_friction_range=tuple(job["friction_range"]),
        )
        if residual:
            kwargs.update(job["residual_settings"])
            kwargs["residual_enabled"] = job["controller"] != "residual_off"
        env = env_type(cfg_type(sim=sim, **kwargs))
        try:
            for entry in entries:
                job = json.loads(Path(entry["job"]).read_text(encoding="utf-8"))
                if (
                    job["controller"].startswith("residual") != residual
                    or job["num_envs"] != env.num_envs
                    or job["episode_seconds"] != env.cfg.episode_length_s
                ):
                    raise ValueError(
                        "Batched jobs require the same environment type, count and horizon."
                    )
                env.cfg.object_mass_range = tuple(job["mass_range_kg"])
                env.cfg.object_friction_range = tuple(job["friction_range"])
                env.episodes.properties.mass_range = env.cfg.object_mass_range
                env.episodes.properties.friction_range = env.cfg.object_friction_range
                env.episodes.properties.seed = job["seed"]
                if residual:
                    env.cfg.residual_enabled = job["controller"] != "residual_off"
                metrics = evaluate(
                    env,
                    controller=job["controller"],
                    episodes=job["episodes"],
                    seed=job["seed"],
                    checkpoint=job.get("checkpoint"),
                )
                metrics["job"] = job
                write_result(entry["metrics"], metrics)
                print(
                    f"{job['id']}: contact {metrics['contact_verified_successes']}/{job['episodes']}, geometric {metrics['geometric_successes']}/{job['episodes']}",
                    flush=True,
                )
        finally:
            env.close()


if __name__ == "__main__":
    main()
