"""Simulator-independent selection of the controlled benchmark training protocol."""

import json
import os
from dataclasses import dataclass
from pathlib import Path


BENCHMARK_DIR = Path(__file__).resolve().parents[3] / "results" / "controlled_benchmark"


@dataclass(frozen=True)
class BenchmarkTraining:
    manifest: dict
    method: str
    multiplier: int
    resume: Path | None
    resume_updates: int | None = None
    base_controller: str = "classical"
    history_steps: int = 0
    history_stride: int = 2
    directional_safety_gate: bool = False
    max_downward_force_n: float = 2.0

    @property
    def settings(self):
        return self.manifest["training"]

    @property
    def start_updates(self):
        return (
            self.resume_updates
            if self.resume_updates is not None
            else self.settings["ppo_updates"] * (self.multiplier // 2)
        )

    @property
    def target_updates(self):
        return self.settings["ppo_updates"] * self.multiplier

    @property
    def run_updates(self):
        return self.target_updates - self.start_updates

    @property
    def checkpoint_interval(self):
        return self.settings["checkpoints"]["interval_updates"]

    @property
    def ppo_kwargs(self):
        return {
            "num_steps_per_env": self.settings["rollout_steps_per_env"],
            "benchmark_ppo": self.settings["ppo"],
        }

    @property
    def physics(self):
        return self.manifest["shared_control"]["physics"]

    @property
    def runs_dir(self):
        group = self.method if self.multiplier == 1 else "extended_training"
        return BENCHMARK_DIR / group / "runs"

    def is_checkpoint_update(self, updates):
        return self.start_updates < updates <= self.target_updates and (
            updates == self.target_updates or updates % self.checkpoint_interval == 0
        )

    def transitions(self, updates):
        return (
            self.settings["num_envs"] * self.settings["rollout_steps_per_env"] * updates
        )

    def environment_kwargs(self):
        properties = self.settings["object_properties"]
        kwargs = {
            "controlled_benchmark": True,
            "training_reward_profile": self.settings["task_reward"],
            "seed": self.settings["pilot_seed"],
            "episode_length_s": self.settings["episode_horizon_s"],
            "object_mass_range": tuple(properties["mass_kg"]["range"]),
            "object_friction_range": tuple(properties["friction"]["range"]),
        }
        if self.method == "residual_rl":
            residual = self.settings["residual_rl"]
            kwargs.update(
                residual_arm_scale=residual["arm_scale"],
                residual_finger_effort_n=residual["finger_effort_n"],
                residual_cost=residual["active_residual_cost"],
            )
            if (
                self.base_controller != "classical"
                or self.history_steps > 0
                or self.directional_safety_gate
            ):
                kwargs.update(
                    base_controller=self.base_controller,
                    history_steps=self.history_steps,
                    history_stride=self.history_stride,
                    directional_safety_gate=self.directional_safety_gate,
                    max_downward_force_n=self.max_downward_force_n,
                )
        return kwargs


def select_training(parser, args, method):
    """Resolve the same preset in both trainers before launching the simulator."""
    multiplier = getattr(args, "benchmark_budget_multiplier", None)
    horizon_override = getattr(args, "benchmark_episode_horizon_s", None)
    if not args.controlled_benchmark:
        if multiplier is not None:
            parser.error(
                "--benchmark-budget-multiplier requires --controlled-benchmark."
            )
        if horizon_override is not None:
            parser.error(
                "--benchmark-episode-horizon-s requires --controlled-benchmark."
            )
        return None
    if getattr(args, "mode", "ppo") != "ppo":
        if multiplier is not None:
            parser.error("--benchmark-budget-multiplier requires --mode ppo.")
        if horizon_override is not None:
            parser.error("--benchmark-episode-horizon-s requires --mode ppo.")
        return None
    if horizon_override is not None:
        if method != "direct_rl":
            parser.error(
                "--benchmark-episode-horizon-s is only supported for direct_rl."
            )
        if horizon_override <= 0:
            parser.error("--benchmark-episode-horizon-s must be positive.")
    if getattr(args, "output_dir", None) is not None:
        parser.error("Controlled benchmark runs allocate their own output directory.")
    if (
        getattr(args, "distributed", False)
        or int(os.environ.get("WORLD_SIZE", "1")) != 1
    ):
        parser.error("Use one training process for the configured environment budget.")

    multiplier = multiplier or 1
    if multiplier != 1 and (
        method != "direct_rl" or not args.resume or not args.resume.is_file()
    ):
        parser.error(
            "Extended training requires an existing Direct RL benchmark checkpoint via --resume."
        )
    resume = args.resume.resolve() if args.resume else None
    if resume and not resume.is_file():
        parser.error(f"Checkpoint does not exist: {resume}")
    manifest = json.loads((BENCHMARK_DIR / "config.json").read_text(encoding="utf-8"))
    if horizon_override is not None:
        manifest["training"]["episode_horizon_s"] = float(horizon_override)
    completed = None
    if resume:
        import torch

        info = (
            torch.load(resume, weights_only=True, map_location="cpu").get("infos") or {}
        )
        completed = info.get("completed_updates")
        allowed_budgets = (
            {multiplier, multiplier // 2} if method == "direct_rl" else {1}
        )
        if (
            info.get("method") != method
            or info.get("budget_multiplier") not in allowed_budgets
            or not isinstance(completed, int)
            or completed <= 0
        ):
            parser.error(
                "Resume requires a checkpoint from this benchmark method and budget."
            )
        base = manifest["training"]["ppo_updates"]
        if not base * (multiplier // 2) <= completed < base * multiplier:
            parser.error(
                "Resume checkpoint must precede the target and complete the preceding budget."
            )
        if (
            info["budget_multiplier"] != multiplier
            and completed != base * info["budget_multiplier"]
        ):
            parser.error(
                "A continuation into a larger budget requires the final checkpoint of the preceding budget."
            )
    benchmark = BenchmarkTraining(
        manifest,
        method,
        multiplier,
        resume,
        completed,
        base_controller=getattr(args, "base_controller", "classical"),
        history_steps=getattr(args, "history_steps", 0),
        history_stride=getattr(args, "history_stride", 2),
        directional_safety_gate=getattr(args, "directional_safety_gate", False),
        max_downward_force_n=getattr(args, "max_downward_force", 2.0),
    )
    settings = benchmark.settings
    if (
        horizon_override is None
        and settings["episode_horizon_s"]
        != manifest["shared_control"]["episode"]["timeout_s"]
    ):
        parser.error("The training horizon disagrees with the shared episode timeout.")
    if benchmark.checkpoint_interval < 1:
        parser.error("The benchmark checkpoint interval must be positive.")
    if any(
        prop["distribution"] != "uniform"
        for prop in settings["object_properties"].values()
    ):
        parser.error("Benchmark object properties must use uniform sampling.")
    base_budget = benchmark.transitions(settings["ppo_updates"])
    if not (
        base_budget
        == settings["environment_transitions"]
        == settings["checkpoints"]["matched_budget_milestone"]
    ):
        parser.error(
            "The configured transition budget disagrees with the PPO rollout dimensions."
        )
    if multiplier != 1:
        extended = manifest["evaluation"]["experiments"][
            "D_extended_direct_rl_training"
        ]
        budgets = extended["direct_rl_cumulative_budgets"]
        budget = next(item for item in budgets if item["multiplier"] == multiplier)
        if (
            benchmark.target_updates,
            benchmark.transitions(benchmark.target_updates),
        ) != (budget["ppo_updates"], budget["environment_transitions"]):
            parser.error(
                "The extended transition budget disagrees with the PPO rollout dimensions."
            )
    return benchmark
