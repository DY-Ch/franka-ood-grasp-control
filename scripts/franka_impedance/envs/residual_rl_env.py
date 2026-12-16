"""Cartesian impedance grasp with bounded learned effort corrections."""

import torch
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse

from franka_impedance.controllers.cartesian_impedance import (
    CLASSICAL_CONTROLLERS,
    build_classical_controller,
)
from franka_impedance.controllers.residual_effort import (
    CLOSING_EFFORT_N,
    OPENING_EFFORT_N,
    apply_directional_safety_gate,
    compose_residual_action,
)
from franka_impedance.envs.direct_rl_env import DirectGraspCfg, DirectGraspEnv
from franka_impedance.envs.grasp_task import OBSERVATION_DIM

BASE_RESIDUAL_OBSERVATION_DIM = OBSERVATION_DIM + 3 + 8 + 1
HISTORY_FRAME_DIM = 14
RESIDUAL_OBSERVATION_DIM = BASE_RESIDUAL_OBSERVATION_DIM


def history_observation_dim(history_steps: int, history_stride: int) -> int:
    if history_steps <= 0:
        return 0
    num_frames = (history_steps + history_stride - 1) // history_stride
    return num_frames * HISTORY_FRAME_DIM


@configclass
class ResidualGraspCfg(DirectGraspCfg):
    observation_space = BASE_RESIDUAL_OBSERVATION_DIM
    residual_arm_scale: float = 0.02
    residual_finger_effort_n: float = 2.0
    residual_cost: float = 0.002
    residual_enabled: bool = True
    base_controller: str = "classical"
    history_steps: int = 0
    history_stride: int = 2
    directional_safety_gate: bool = False
    max_downward_force_n: float = 2.0

    def __post_init__(self):
        if self.base_controller not in CLASSICAL_CONTROLLERS:
            raise ValueError(
                f"Unsupported base_controller '{self.base_controller}'. Expected one of {CLASSICAL_CONTROLLERS}."
            )
        if self.history_steps < 0 or self.history_stride < 1:
            raise ValueError("history_steps must be >= 0 and history_stride must be >= 1.")
        if self.max_downward_force_n < 0.0:
            raise ValueError("max_downward_force_n must be nonnegative.")
        self.observation_space = BASE_RESIDUAL_OBSERVATION_DIM + history_observation_dim(
            self.history_steps, self.history_stride
        )


class ResidualGraspEnv(DirectGraspEnv):
    """Use the classical or adaptive impedance controller as the zero-residual policy."""

    legacy_gripper_effort_n = (OPENING_EFFORT_N, CLOSING_EFFORT_N)

    def __init__(self, cfg: ResidualGraspCfg):
        if not 0.0 < cfg.residual_arm_scale <= 1.0:
            raise ValueError("Residual arm scale must be in (0, 1].")
        if cfg.residual_finger_effort_n <= 0.0 or cfg.residual_cost < 0.0:
            raise ValueError(
                "Residual finger effort must be positive and cost nonnegative."
            )
        super().__init__(cfg)
        self.controller = build_classical_controller(cfg.base_controller, self)
        self.residual_actions = torch.zeros_like(self.actions)
        self.baseline_actions = torch.zeros_like(self.actions)
        self.applied_residual = torch.zeros_like(self.actions)
        if cfg.history_steps > 0:
            self._history_buffer = torch.zeros(
                (self.num_envs, cfg.history_steps, HISTORY_FRAME_DIM),
                device=self.device,
            )
            self._history_step_tag = torch.full(
                (self.num_envs,), -1, dtype=torch.long, device=self.device
            )

    def _update_history_observation(
        self,
        base_pose: torch.Tensor,
        target_error_b: torch.Tensor,
        baseline: torch.Tensor,
    ) -> torch.Tensor:
        history_steps = int(getattr(self.cfg, "history_steps", 0))
        history_stride = int(getattr(self.cfg, "history_stride", 2))
        if not hasattr(self, "_history_buffer"):
            self._history_buffer = torch.zeros(
                (self.num_envs, history_steps, HISTORY_FRAME_DIM),
                device=base_pose.device,
            )
            self._history_step_tag = torch.full(
                (self.num_envs,), -1, dtype=torch.long, device=base_pose.device
            )

        vel_store = getattr(self.robot.data, "body_link_vel_w", None)
        if vel_store is not None:
            hand_vel_w = vel_store.torch[:, self.observations.ee_body_id, :3]
            ee_vel_b = torch.where(
                self.controller.ready[:, None],
                quat_apply_inverse(base_pose[:, 3:7], hand_vel_w),
                0.0,
            )
        else:
            ee_vel_b = torch.zeros_like(target_error_b)

        payload_force = getattr(
            self.controller,
            "payload_force_n",
            getattr(
                self.controller,
                "compensation_force_n",
                torch.zeros(self.num_envs, device=base_pose.device),
            ),
        )
        frame = torch.cat(
            (target_error_b, ee_vel_b, baseline[:, :7], (payload_force / 30.0)[:, None]),
            dim=-1,
        )

        current_steps = self.episodes.elapsed_steps
        needs_push = current_steps != self._history_step_tag
        if needs_push.any():
            fresh = needs_push & (self._history_step_tag < 0)
            rolling = needs_push & (self._history_step_tag >= 0)
            if fresh.any():
                self._history_buffer[fresh] = frame[fresh, None, :]
            if rolling.any():
                self._history_buffer[rolling] = torch.cat(
                    (self._history_buffer[rolling, 1:], frame[rolling, None, :]),
                    dim=1,
                )
            self._history_step_tag[needs_push] = current_steps[needs_push]

        indices = list(range(history_steps - 1, -1, -history_stride))
        return self._history_buffer[:, indices, :].reshape(self.num_envs, -1)

    def _get_observations(self) -> dict[str, torch.Tensor]:
        state = super()._get_observations()["policy"]
        baseline = self.controller.act().clamp(-1.0, 1.0)
        base_pose = self.robot.data.root_link_pose_w.torch
        hand_pose = self.robot.data.body_link_pose_w.torch[
            :, self.observations.ee_body_id
        ]
        target_error_b = quat_apply_inverse(
            base_pose[:, 3:7], self.controller.target - hand_pose[:, :3]
        )
        target_error_b = torch.where(
            self.controller.ready[:, None], target_error_b, 0.0
        )
        progress = (self.episodes.elapsed_steps.float() / self.episodes.max_steps)[
            :, None
        ]
        obs_parts = [state, target_error_b, baseline, progress]
        if getattr(self.cfg, "history_steps", 0) > 0:
            obs_parts.append(
                self._update_history_observation(base_pose, target_error_b, baseline)
            )
        return {"policy": torch.cat(obs_parts, dim=-1)}

    def _active_residual(self) -> torch.Tensor:
        if not self.cfg.residual_enabled:
            return torch.zeros_like(self.residual_actions)
        grasp_start = self.controller.settle_steps + 450
        active = self.controller.ready & (self.episodes.elapsed_steps >= grasp_start)
        active_res = torch.where(active[:, None], self.residual_actions, 0.0)
        if getattr(self.cfg, "directional_safety_gate", False) and active.any():
            jacobian = self.robot.data.body_link_jacobian_w.torch
            body_pose = self.robot.data.body_link_pose_w.torch
            ee_id = self.observations.ee_body_id
            jac_idx = ee_id - 1 if jacobian.shape[1] + 1 == body_pose.shape[1] else ee_id
            gated = apply_directional_safety_gate(
                active_res,
                jacobian[:, jac_idx, :3, :7],
                self.control.limits,
                arm_effort_scale=self.cfg.arm_effort_scale,
                residual_arm_scale=self.cfg.residual_arm_scale,
                max_downward_force_n=getattr(self.cfg, "max_downward_force_n", 2.0),
            )
            active_res = torch.where(active[:, None], gated, 0.0)
        return active_res

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        if actions.shape != self.residual_actions.shape:
            raise ValueError(
                f"Expected residual actions with shape {tuple(self.residual_actions.shape)}"
            )
        self.residual_actions.copy_(actions.clamp(-1.0, 1.0))
        self.baseline_actions.copy_(self.controller.act())
        self.applied_residual.copy_(self._active_residual())
        self.actions.copy_(
            compose_residual_action(
                self.baseline_actions,
                self.applied_residual,
                arm_effort_scale=self.cfg.arm_effort_scale,
                residual_arm_scale=self.cfg.residual_arm_scale,
                residual_finger_effort_n=self.cfg.residual_finger_effort_n,
                opening_effort_n=self.gripper_opening_n,
                closing_effort_n=self.gripper_closing_n,
            )
        )

    def _get_rewards(self) -> torch.Tensor:
        task_reward = super()._get_rewards()
        self.extras["task_reward"] = task_reward
        benchmark_reward = self.cfg.training_reward_profile is not None
        residual = self.applied_residual if benchmark_reward else self._active_residual()
        penalty = (
            self.step_dt
            * self.cfg.residual_cost
            * residual.square().mean(dim=-1)
        )
        if benchmark_reward:
            self.extras["residual_penalty"] = penalty
            self.extras["log"]["Benchmark/residual_penalty_mean"] = penalty.mean()
        return task_reward - penalty

    def _reset_idx(self, env_ids) -> None:
        super()._reset_idx(env_ids)
        if hasattr(self, "controller"):
            self.controller.reset(env_ids)
            self.residual_actions[env_ids] = 0.0
            self.baseline_actions[env_ids] = 0.0
            self.applied_residual[env_ids] = 0.0
        if hasattr(self, "_history_buffer"):
            self._history_buffer[env_ids] = 0.0
            self._history_step_tag[env_ids] = -1
