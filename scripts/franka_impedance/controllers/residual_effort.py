"""Compose bounded residual efforts with the fixed impedance action."""

import torch


OPENING_EFFORT_N = 1.05
CLOSING_EFFORT_N = 17.5


def apply_directional_safety_gate(
    residual: torch.Tensor,
    jacobian_lin_w: torch.Tensor,
    joint_effort_limits: torch.Tensor,
    *,
    arm_effort_scale: float,
    residual_arm_scale: float,
    max_downward_force_n: float = 2.0,
    damping: float = 1e-4,
) -> torch.Tensor:
    """Project residual arm/gripper commands onto an OOD-safe lifting half-space.

    1. Arm joints: via the damped task-space pseudoinverse of the world linear
       Jacobian, compute the vertical force delta_Fz induced by the residual
       torque and project out any downward lift-weakening component exceeding
       max_downward_force_n while preserving lateral/damping adjustments.
    2. Gripper joint: enforce non-positive normalized residual (<= 0.0) so
       closing grasp effort (35 N) is never weakened on low-friction objects.
    """
    if residual.ndim != 2 or residual.shape[1] != 8:
        raise ValueError("Residual must have shape (num_envs, 8).")
    if jacobian_lin_w.shape != (residual.shape[0], 3, 7):
        raise ValueError("Linear Jacobian must have shape (num_envs, 3, 7).")
    if joint_effort_limits.ndim != 2 or joint_effort_limits.shape[1] < 7:
        raise ValueError("Joint effort limits must have shape (num_envs, >=7).")

    safe = residual.clamp(-1.0, 1.0).clone()
    torque_scale = (residual_arm_scale / arm_effort_scale) * (
        arm_effort_scale * joint_effort_limits[:, :7]
    )
    jm = jacobian_lin_w * torque_scale[:, None, :]
    jjt = torch.bmm(jacobian_lin_w, jacobian_lin_w.transpose(1, 2))
    eye = torch.eye(3, device=residual.device, dtype=residual.dtype).unsqueeze(0)
    ez = (
        torch.tensor([0.0, 0.0, 1.0], device=residual.device, dtype=residual.dtype)
        .view(1, 3, 1)
        .expand(residual.shape[0], 3, 1)
    )
    w = torch.linalg.solve(jjt + damping * eye, ez)
    a = torch.bmm(jm.transpose(1, 2), w).squeeze(-1)

    fz = (a * safe[:, :7]).sum(dim=-1)
    violation = (fz + max_downward_force_n).clamp(max=0.0)
    denom = a.square().sum(dim=-1).clamp(min=1e-12)
    safe[:, :7] = (safe[:, :7] - (violation / denom)[:, None] * a).clamp(-1.0, 1.0)
    safe[:, 7] = safe[:, 7].clamp(max=0.0)
    return safe


def compose_residual_action(
    baseline: torch.Tensor,
    residual: torch.Tensor,
    *,
    arm_effort_scale: float,
    residual_arm_scale: float,
    residual_finger_effort_n: float,
    opening_effort_n: float = OPENING_EFFORT_N,
    closing_effort_n: float = CLOSING_EFFORT_N,
) -> torch.Tensor:
    """Return the common effort interface's normalized equivalent command.

    Arm corrections are a fraction of each joint's effort limit. The finger
    correction is in newtons and is added before the shared joint-limit guard.
    The result may exceed [-1, 1], preserving the residual sum before the
    environment applies its command bounds.
    """
    if baseline.shape != residual.shape or baseline.ndim != 2 or baseline.shape[1] != 8:
        raise ValueError("Baseline and residual must have matching (num_envs, 8) shapes.")
    base = baseline.clamp(-1.0, 1.0)
    correction = residual.clamp(-1.0, 1.0)
    arm = base[:, :7] + (residual_arm_scale / arm_effort_scale) * correction[:, :7]
    base_finger = base[:, 7] * torch.where(
        base[:, 7] > 0.0, opening_effort_n, closing_effort_n
    )
    finger_effort = base_finger + residual_finger_effort_n * correction[:, 7]
    finger = finger_effort / torch.where(
        finger_effort > 0.0, opening_effort_n, closing_effort_n
    )
    return torch.cat((arm, finger[:, None]), dim=-1)
