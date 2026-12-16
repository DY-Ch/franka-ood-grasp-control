"""One paired, pre-reset evaluation loop for all benchmark controllers."""

import json
from hashlib import sha256
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

import torch

from franka_impedance.envs.object_properties import EpisodePropertyRecord
from franka_impedance.rl.benchmark import _git_output


class ChannelStatistics:
    """Streaming, step-weighted statistics; retain no trajectory tensors."""

    def __init__(self, channels, device):
        self.count = 0
        self.total = torch.zeros(channels, dtype=torch.float64, device=device)
        self.absolute = torch.zeros_like(self.total)
        self.squares = torch.zeros_like(self.total)
        self.minimum = torch.full_like(self.total, float("inf"))
        self.maximum = torch.full_like(self.total, -float("inf"))
        self.finite = torch.ones((), dtype=torch.bool, device=device)

    def add(self, values):
        if not values.numel():
            return
        self.finite &= torch.isfinite(values).all()
        values = values.double()
        self.count += len(values)
        self.total += values.sum(0)
        self.absolute += values.abs().sum(0)
        self.squares += values.square().sum(0)
        self.minimum = torch.minimum(self.minimum, values.amin(0))
        self.maximum = torch.maximum(self.maximum, values.amax(0))

    def result(self):
        if not self.finite:
            raise RuntimeError("Nonfinite effort or contact measurement.")
        if not self.count:
            raise RuntimeError("No pre-reset measurements were captured.")
        return dict(
            samples=self.count,
            mean=(self.total / self.count).tolist(),
            mean_abs=(self.absolute / self.count).tolist(),
            rms=(self.squares / self.count).sqrt().tolist(),
            min=self.minimum.tolist(),
            max=self.maximum.tolist(),
        )


class EvaluationCapture:
    """Sample post-clip actuator commands and contacts before automatic resets."""

    def __init__(self, env):
        self.env = env
        self.active = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        self.effort = ChannelStatistics(8, env.device)
        self.contact = ChannelStatistics(2, env.device)
        self.effort_calls = self.contact_calls = 0
        self.within_bounds = torch.ones((), dtype=torch.bool, device=env.device)
        self.residual = (
            ChannelStatistics(8, env.device)
            if hasattr(env, "applied_residual")
            else None
        )
        self.nonzero_residual_steps = torch.zeros(
            (), dtype=torch.long, device=env.device
        )

    def capture_effort(self, _command, applied):
        self.within_bounds &= (
            (applied >= self.env.control.lower - 1e-5)
            & (applied <= self.env.control.upper + 1e-5)
        ).all()
        self.effort.add(applied[self.active])
        if self.residual is not None:
            correction = self.env.applied_residual[self.active]
            self.residual.add(correction)
            self.nonzero_residual_steps += correction.ne(0).any(dim=-1).sum()
        self.effort_calls += 1

    def capture_step(self, _obs, _distance, left, right, *_args):
        if left is None or right is None:
            raise RuntimeError(
                "Benchmark evaluation requires both cube contact sensors."
            )
        self.contact.add(torch.stack((left, right), -1)[self.active])
        self.contact_calls += 1


def evaluate(env, *, controller, episodes, seed, checkpoint=None):
    """Return paired per-episode outcomes, provenance and physical command statistics."""
    from franka_impedance.controllers.cartesian_impedance import (
        CLASSICAL_CONTROLLERS,
        build_classical_controller,
    )
    from franka_impedance.rl.ppo import load_actor
    from tensordict import TensorDict

    actor = load_actor(env, checkpoint, seed) if checkpoint else None
    classical = (
        build_classical_controller(controller, env)
        if controller in CLASSICAL_CONTROLLERS
        else None
    )
    # Wrapper construction may reset. Always start the measured rollout at draw 0.
    env.episodes.episode_number.zero_()
    obs = env.reset(seed=seed)[0]
    properties = EpisodePropertyRecord(env)
    capture = EvaluationCapture(env)
    previous = env.step_recorder
    env.step_recorder = capture
    completed = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    quota = (
        episodes + env.num_envs - 1 - torch.arange(env.num_envs, device=env.device)
    ) // env.num_envs
    returns = torch.zeros(env.num_envs, device=env.device)
    lengths = torch.zeros_like(completed)
    outcomes = []
    try:
        with torch.no_grad():
            for _ in range(env.episodes.max_steps * int(quota.max())):
                active = completed < quota
                capture.active = active
                if classical:
                    action = classical.act()
                elif actor:
                    action = actor(
                        TensorDict(obs, batch_size=[env.num_envs]),
                        stochastic_output=False,
                    )
                else:
                    action = torch.zeros_like(env.actions)
                if controller == "residual_off":
                    action.zero_()
                if not torch.isfinite(action).all():
                    raise RuntimeError("Nonfinite policy action.")
                obs, reward, success, timeout, extras = env.step(action)
                if (
                    not torch.isfinite(obs["policy"]).all()
                    or not torch.isfinite(reward).all()
                ):
                    raise RuntimeError("Nonfinite evaluation state or reward.")
                if controller == "residual_off" and torch.count_nonzero(
                    env.applied_residual
                ):
                    raise RuntimeError("Residual OFF applied a nonzero correction.")
                returns += torch.where(active, extras.get("task_reward", reward), 0)
                lengths += active
                done = (success | timeout) & active
                properties.record(done, completed)
                for sample in properties.samples[len(outcomes) :]:
                    i = sample["environment"]
                    outcomes.append(
                        {
                            **sample,
                            "seed": seed,
                            "geometric_success": bool(success[i]),
                            "contact_verified_success": bool(
                                extras["grasp_success"][i]
                            ),
                            "steps": int(lengths[i]),
                            "task_return": float(returns[i]),
                        }
                    )
                returns.masked_fill_(success | timeout, 0)
                lengths.masked_fill_(success | timeout, 0)
                completed += done
                if classical:
                    classical.reset(success | timeout)
                if (completed == quota).all():
                    break
    finally:
        env.step_recorder = previous
    if len(outcomes) != episodes or capture.effort_calls != capture.contact_calls:
        raise RuntimeError("Incomplete evaluation or missing pre-reset measurements.")
    if not capture.within_bounds:
        raise RuntimeError("Post-clip command exceeds the actuator envelope.")
    if controller == "residual_off" and capture.nonzero_residual_steps:
        raise RuntimeError("Residual OFF applied a nonzero pre-reset correction.")
    outcomes.sort(key=lambda sample: (sample["environment"], sample["episode"]))
    geometric = sum(row["geometric_success"] for row in outcomes)
    contact = sum(row["contact_verified_success"] for row in outcomes)
    packages = {}
    for package in ("isaaclab", "isaaclab-newton", "rsl-rl-lib", "torch"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    identity = None
    if checkpoint:
        source = Path(checkpoint).read_bytes()
        saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
        identity = dict(
            path=str(checkpoint),
            sha256=sha256(source).hexdigest(),
            infos=saved.get("infos"),
        )
    return dict(
        schema_version=1,
        controller=controller,
        checkpoint=identity,
        controlled_benchmark=env.cfg.controlled_benchmark,
        seed=seed,
        environments=env.num_envs,
        episodes=episodes,
        episode_results=outcomes,
        geometric_successes=geometric,
        contact_verified_successes=contact,
        geometric_success_rate=geometric / episodes,
        contact_verified_success_rate=contact / episodes,
        mean_episode_steps=sum(row["steps"] for row in outcomes) / episodes,
        mean_episode_return=sum(row["task_return"] for row in outcomes) / episodes,
        effort_statistics=capture.effort.result(),
        contact_statistics=capture.contact.result(),
        residual_statistics=capture.residual.result()
        if capture.residual is not None
        else None,
        nonzero_residual_environment_steps=int(capture.nonzero_residual_steps),
        measurement_channels=dict(
            effort=[f"panda_joint{i}" for i in range(1, 8)] + ["panda_finger_joint1"],
            contact=["left_cube_normal_n", "right_cube_normal_n"],
        ),
        measurement_definition="Post-clip actuator target commands (arm Nm, driven finger N), not measured joint torques; cube normal contact N. Every active control step, including terminal, before reset. Step-weighted statistics.",
        physical_effort_limits=env.control.limits.tolist(),
        command_lower=env.control.lower.tolist(),
        command_upper=env.control.upper.tolist(),
        mass_range_kg=list(env.cfg.object_mass_range),
        friction_range=list(env.cfg.object_friction_range),
        physics_dt=env.cfg.sim.dt,
        physics_substeps=env.cfg.sim.physics.num_substeps,
        episode_seconds=env.cfg.episode_length_s,
        versions=packages,
        git_revision=_git_output("rev-parse", "HEAD"),
        git_status=_git_output("status", "--short"),
    )


def write_result(path, metrics):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
