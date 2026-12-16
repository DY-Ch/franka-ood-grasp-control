"""Cartesian impedance grasp controllers on the shared effort interface."""

import torch

from isaaclab.utils.math import compute_pose_error, quat_apply, quat_apply_inverse

G_ACCEL = 9.81
CLASSICAL_CONTROLLERS = ("classical", "integral_impedance", "adaptive_payload")


class CartesianImpedanceGrasp:
    """Track a nominal grasp with a Jacobian-transpose Cartesian spring and damper.

    The target is planned once from the settled cube pose. Joint torques use the
    same 10%-of-limit action path as the existing scripted physics validation.
    No observed contact force, mass, or friction changes the trajectory or gains.
    """

    settle_steps = 36
    phases = (
        ("approach", 200),
        ("descend", 150),
        ("close", 100),
        ("lift", 200),
        ("hold", 120),
    )
    lift_start_step = settle_steps + 200 + 150 + 100  # step 486

    def __init__(self, env):
        self.env = env
        self.robot = env.robot.data
        self.hand_id = env.observations.ee_body_id
        self.arm_ids = env.control.arm_joint_ids
        self.finger_ids = env.robot.find_bodies(
            ["panda_leftfinger", "panda_rightfinger"], preserve_order=True
        )[0]
        self.ready = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self.start = env.actions.new_zeros((env.num_envs, 3))
        self.pinch = torch.zeros_like(self.start)
        self.above = torch.zeros_like(self.start)
        self.lifted = torch.zeros_like(self.start)
        self.target = torch.zeros_like(self.start)
        self.down = env.actions.new_tensor([0.0, 1.0, 0.0, 0.0]).expand(env.num_envs, -1)

    @property
    def dt(self) -> float:
        return float(getattr(self.env, "step_dt", 1.0 / 120.0))

    def reset(self, env_ids=None):
        """Forget a completed episode before its next settle-and-plan phase."""
        if env_ids is None:
            self.ready[:] = False
            self.target[:] = 0.0
        else:
            self.ready[env_ids] = False
            self.target[env_ids] = 0.0

    @classmethod
    def phase_name(cls, elapsed_step):
        """Name the scheduled phase for a single episode step."""
        if elapsed_step < cls.settle_steps:
            return "settle"
        cursor = cls.settle_steps
        for label, steps in cls.phases:
            cursor += steps
            if elapsed_step < cursor:
                return label
        return "hold"

    def _plan(self, env_ids):
        hand = self.robot.body_link_pose_w.torch[env_ids, self.hand_id]
        fingers = self.robot.body_link_pose_w.torch[env_ids][:, self.finger_ids]
        finger_midpoint = fingers[:, :, :3].mean(dim=1)
        tip_offset = quat_apply_inverse(hand[:, 3:7], finger_midpoint - hand[:, :3])
        # The authored finger pads are 45.25 mm beyond the finger origins.
        tip_offset[:, 2] += 0.04525
        cube_center = self.env.scene["object"].data.root_link_pose_w.torch[env_ids, :3]
        pinch = cube_center - quat_apply(self.down[env_ids], tip_offset)
        self.start[env_ids] = hand[:, :3]
        self.pinch[env_ids] = pinch
        self.above[env_ids] = pinch + hand.new_tensor([0.0, 0.0, 0.12])
        self.lifted[env_ids] = pinch + hand.new_tensor([0.0, 0.0, 0.155])
        self.ready[env_ids] = True

    @staticmethod
    def _smooth_target(start, end, tick, steps):
        fraction = ((tick + 1).float() / (0.8 * steps)).clamp(0.0, 1.0)
        fraction = fraction.square() * (3.0 - 2.0 * fraction)
        return torch.lerp(start, end, fraction[:, None])

    def _compute_wrench(self, pos_error, rot_error, twist, elapsed):
        wrench = torch.cat((300.0 * pos_error, 25.0 * rot_error), dim=-1)
        wrench -= twist * pos_error.new_tensor([30.0, 30.0, 30.0, 5.0, 5.0, 5.0])
        return wrench

    def act(self):
        """Return the eight normalized actions for the current episode steps."""
        elapsed = self.env.episodes.elapsed_steps
        newly_ready = torch.nonzero((elapsed >= self.settle_steps) & ~self.ready).flatten()
        if newly_ready.numel():
            self._plan(newly_ready)

        action = torch.zeros_like(self.env.actions)
        if not self.ready.any():
            return action

        target = self.lifted.clone()
        cursor = self.settle_steps
        for label, steps in self.phases:
            active = self.ready & (elapsed >= cursor) & (elapsed < cursor + steps)
            if label == "approach":
                candidate = self._smooth_target(self.start, self.above, elapsed - cursor, steps)
            elif label == "descend":
                candidate = self._smooth_target(self.above, self.pinch, elapsed - cursor, steps)
            elif label == "close":
                candidate = self.pinch
            else:
                candidate = self._smooth_target(self.pinch, self.lifted, elapsed - cursor, steps) if label == "lift" else self.lifted
            target = torch.where(active[:, None], candidate, target)
            cursor += steps

        self.target[:] = torch.where(self.ready[:, None], target, 0.0)

        hand_pose = self.robot.body_link_pose_w.torch[:, self.hand_id]
        pos_error, rot_error = compute_pose_error(
            hand_pose[:, :3], hand_pose[:, 3:7], target, self.down, rot_error_type="axis_angle"
        )
        jacobian = self.robot.body_link_jacobian_w.torch[:, self.hand_id - 1, :, :][:, :, self.arm_ids]
        joint_velocity = self.robot.joint_vel.torch[:, self.arm_ids]
        twist = (jacobian @ joint_velocity.unsqueeze(-1)).squeeze(-1)
        wrench = self._compute_wrench(pos_error, rot_error, twist, elapsed)
        torque = (jacobian.transpose(-1, -2) @ wrench.unsqueeze(-1)).squeeze(-1) - 0.8 * joint_velocity
        scale = self.env.control.limits[:, :7] * self.env.cfg.arm_effort_scale
        action[:, :7] = torch.where(self.ready[:, None], torque / scale, 0.0)
        action[:, 7] = torch.where(self.ready, torch.where(elapsed < self.settle_steps + 350, 1.0, -1.0), 0.0)
        if not torch.isfinite(action).all():
            raise RuntimeError("Cartesian impedance produced a nonfinite action.")
        return action


class IntegralImpedanceGrasp(CartesianImpedanceGrasp):
    """Cartesian impedance with phase-gated anti-windup vertical integral action."""

    def __init__(self, env, *, ki_z: float = 450.0, f_comp_min: float = -9.0, f_comp_max: float = 28.0):
        super().__init__(env)
        self.ki_z = float(ki_z)
        self.f_comp_min = float(f_comp_min)
        self.f_comp_max = float(f_comp_max)
        self.integral_z = env.actions.new_zeros(env.num_envs)

    @property
    def compensation_force_n(self):
        return self.ki_z * self.integral_z

    def reset(self, env_ids=None):
        if env_ids is None:
            self.integral_z[:] = 0.0
        else:
            self.integral_z[env_ids] = 0.0
        super().reset(env_ids)

    def _plan(self, env_ids):
        self.integral_z[env_ids] = 0.0
        super()._plan(env_ids)

    def _compute_wrench(self, pos_error, rot_error, twist, elapsed):
        wrench = super()._compute_wrench(pos_error, rot_error, twist, elapsed)
        lift_active = self.ready & (elapsed >= self.lift_start_step)
        updated_i = (self.integral_z + pos_error[:, 2] * self.dt).clamp(
            self.f_comp_min / self.ki_z,
            self.f_comp_max / self.ki_z,
        )
        self.integral_z = torch.where(lift_active, updated_i, 0.0)
        wrench[:, 2] = wrench[:, 2] + self.ki_z * self.integral_z
        return wrench


class AdaptivePayloadImpedanceGrasp(CartesianImpedanceGrasp):
    """Cartesian impedance with an online payload gravity disturbance observer."""

    def __init__(self, env, *, tau_g: float = 0.45, max_payload_force_n: float = 28.0):
        super().__init__(env)
        self.tau_g = float(tau_g)
        self.max_payload_force_n = float(max_payload_force_n)
        self.payload_force_n = env.actions.new_zeros(env.num_envs)

    @property
    def estimated_mass_kg(self):
        return self.payload_force_n / G_ACCEL

    def reset(self, env_ids=None):
        if env_ids is None:
            self.payload_force_n[:] = 0.0
        else:
            self.payload_force_n[env_ids] = 0.0
        super().reset(env_ids)

    def _plan(self, env_ids):
        self.payload_force_n[env_ids] = 0.0
        super()._plan(env_ids)

    def _compute_wrench(self, pos_error, rot_error, twist, elapsed):
        wrench = super()._compute_wrench(pos_error, rot_error, twist, elapsed)
        lift_active = self.ready & (elapsed >= self.lift_start_step)
        dt = self.dt
        alpha = dt / (self.tau_g + dt)
        # Quasi-static vertical balance: F_PD + F_g_hat ~= m_payload * g
        raw_fg = (wrench[:, 2] + self.payload_force_n).clamp(0.0, self.max_payload_force_n)
        filtered_fg = (1.0 - alpha) * self.payload_force_n + alpha * raw_fg
        self.payload_force_n = torch.where(lift_active, filtered_fg, 0.0)
        wrench[:, 2] = wrench[:, 2] + self.payload_force_n
        return wrench


def build_classical_controller(name: str, env):
    """Instantiate a baseline or adaptive classical impedance controller."""
    if name == "classical":
        return CartesianImpedanceGrasp(env)
    if name == "integral_impedance":
        return IntegralImpedanceGrasp(env)
    if name == "adaptive_payload":
        return AdaptivePayloadImpedanceGrasp(env)
    raise ValueError(f"Unknown classical controller: {name!r}")
