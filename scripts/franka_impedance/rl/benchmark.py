"""Run the matched PPO protocol and publish cumulative-budget checkpoints."""

import json
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from io import BytesIO
from uuid import uuid4

from franka_impedance.cfg.benchmark_training import BENCHMARK_DIR
from franka_impedance.rl.ppo import make_runner


def _git_output(*args):
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=BENCHMARK_DIR.parents[1],
            text=True,
            encoding="utf-8",
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_json(path, data):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _resume_state(path, benchmark, protocol_digest):
    import torch

    source = path.read_bytes()
    state = torch.load(BytesIO(source), weights_only=True, map_location="cpu")
    info = state.get("infos") or {}
    expected = {
        "method": benchmark.method,
        "protocol_sha256": protocol_digest,
        "completed_updates": benchmark.start_updates,
        "cumulative_transitions": benchmark.transitions(benchmark.start_updates),
    }
    if (
        state.get("iter") != benchmark.start_updates - 1
        or any(info.get(key) != value for key, value in expected.items())
        or not info.get("run_id")
    ):
        raise ValueError(
            "Resume checkpoint metadata or cumulative update count disagrees with this protocol."
        )
    if not all(
        key in state
        for key in ("actor_state_dict", "critic_state_dict", "optimizer_state_dict")
    ):
        raise ValueError(
            "Resume requires actor, critic, normalizers and optimizer state."
        )
    return state, {
        "checkpoint": str(path),
        "sha256": sha256(source).hexdigest(),
        "run_id": info["run_id"],
    }


def train_benchmark(env, benchmark, *, max_updates=None):
    import torch
    from rsl_rl.runners import OnPolicyRunner

    from franka_impedance.envs.grasp_rewards import VERTICAL_GRASP_COEFFICIENTS

    settings = benchmark.settings
    stop_updates = (
        min(benchmark.target_updates, benchmark.start_updates + max_updates)
        if max_updates
        else benchmark.target_updates
    )
    protocol = {
        "training": settings,
        "shared_control": benchmark.manifest["shared_control"],
        "task_reward_coefficients": VERTICAL_GRASP_COEFFICIENTS,
    }
    digest = sha256(json.dumps(protocol, sort_keys=True).encode("utf-8")).hexdigest()
    state, parent = (None, None)
    if benchmark.resume:
        state, parent = _resume_state(benchmark.resume, benchmark, digest)

    if env.num_envs != settings["num_envs"]:
        raise ValueError(
            "The benchmark environment count does not match the configured training budget."
        )
    seed = env.cfg.seed
    torch.manual_seed(seed)
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S%fZ}-{uuid4().hex}"
    log_dir = benchmark.runs_dir / run_id
    log_dir.mkdir(parents=True, exist_ok=False)
    print(f"Controlled Benchmark PPO output: {log_dir}", flush=True)

    last_saved = benchmark.start_updates

    def progress(updates):
        return {
            "run_id": run_id,
            "method": benchmark.method,
            "budget_multiplier": benchmark.multiplier,
            "protocol_sha256": digest,
            "completed_updates": updates,
            "cumulative_transitions": benchmark.transitions(updates),
        }

    class BenchmarkRunner(OnPolicyRunner):
        def save(self, path, infos=None):
            # RSL-RL indexes the last update from zero, including after a resume.
            nonlocal last_saved
            updates = self.current_learning_iteration + 1
            if updates <= last_saved or not (
                benchmark.is_checkpoint_update(updates) or updates == stop_updates
            ):
                return
            info = {
                **progress(updates),
                "ppo": settings["ppo"],
                "environment": benchmark.environment_kwargs(),
                "observation_dim": env.cfg.observation_space,
                "action_dim": env.cfg.action_space,
            }
            target = log_dir / f"transitions_{info['cumulative_transitions']:08d}.pt"
            temporary = target.with_suffix(".pt.tmp")
            super().save(str(temporary), info)
            temporary.replace(target)
            last_saved = updates
            _write_json(log_dir / "progress.json", {**info, "checkpoint": target.name})
            print(f"Controlled Benchmark checkpoint: {target}", flush=True)

    runner = make_runner(
        env,
        seed,
        iterations=benchmark.target_updates,
        # The runner offers a save after every update. The hook selects milestones.
        save_interval=1,
        log_dir=str(log_dir),
        experiment_name=f"controlled_benchmark_{benchmark.method}",
        runner_type=BenchmarkRunner,
        **benchmark.ppo_kwargs,
    )
    zero_mean = (
        benchmark.method == "residual_rl"
        and settings["residual_rl"]["zero_mean_initialization"]
    )
    if state is not None:
        runner.alg.load(state, load_cfg=None, strict=True)
        runner.logger.tot_timesteps = benchmark.transitions(benchmark.start_updates)
    elif zero_mean:
        # Deterministic inference starts at zero correction. PPO still samples its Gaussian.
        final_layer = runner.alg.get_policy().mlp[-1]
        torch.nn.init.zeros_(final_layer.weight)
        torch.nn.init.zeros_(final_layer.bias)

    _write_json(
        log_dir / "run_config.json",
        {
            **protocol,
            **progress(benchmark.start_updates),
            "target_updates": benchmark.target_updates,
            "target_transitions": benchmark.transitions(benchmark.target_updates),
            "additional_updates": stop_updates - benchmark.start_updates,
            "stop_updates_this_invocation": stop_updates,
            "stop_transitions_this_invocation": benchmark.transitions(stop_updates),
            "initialization": "checkpoint" if parent else "fresh",
            "zero_mean_actor_initialization": zero_mean and state is None,
            "parent": parent,
            "seed": seed,
            "resolved_environment": {
                **benchmark.environment_kwargs(),
                "device": str(env.device),
                "num_envs": env.num_envs,
                "observation_dim": env.cfg.observation_space,
                "action_dim": env.cfg.action_space,
                "physics_dt": env.cfg.sim.dt,
                "physics_substeps": env.cfg.sim.physics.num_substeps,
                "decimation": env.cfg.decimation,
                "arm_effort_scale": env.cfg.arm_effort_scale,
                "joint_damping": env.cfg.joint_damping,
                "gravity_compensation": env.cfg.gravity_compensation,
                "gripper_active_braking": env.cfg.gripper_active_braking,
                "gripper_opening_n": env.gripper_opening_n,
                "gripper_closing_n": env.gripper_closing_n,
            },
            "runner_config": runner.cfg,
            "optimizer_defaults": runner.alg.optimizer.defaults,
            "optimizer_learning_rates": [
                group["lr"] for group in runner.alg.optimizer.param_groups
            ],
            "started_at_utc": now.isoformat(),
            "argv": sys.argv,
            "git_revision": _git_output("rev-parse", "HEAD"),
            "git_status": _git_output("status", "--short"),
            "rsl_rl_version": version("rsl-rl-lib"),
            "torch_version": str(torch.__version__),
        },
    )
    _write_json(log_dir / "progress.json", {**progress(last_saved), "checkpoint": None})
    runner.current_learning_iteration = benchmark.start_updates
    runner.learn(num_learning_iterations=stop_updates - benchmark.start_updates)
    if last_saved != stop_updates:
        raise RuntimeError("PPO ended without the final cumulative-budget checkpoint.")
    return log_dir
