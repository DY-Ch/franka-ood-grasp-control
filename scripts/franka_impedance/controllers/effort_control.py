"""Common eight-channel effort interface for the Franka grasp task.

Channels 0-6 command arm joint torques (N m); channel 7 commands the driven
gripper finger's signed effort (N). The second finger is coupled in the USD
asset and is deliberately not commanded independently.
"""

import torch


ARM_JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]
GRIPPER_JOINT_NAME = "panda_finger_joint1"
EFFORT_JOINT_NAMES = ARM_JOINT_NAMES + [GRIPPER_JOINT_NAME]
BENCHMARK_ARM_EFFORT_FRACTION = 0.5
BENCHMARK_CLOSING_EFFORT_N = 35.0
BENCHMARK_OPENING_EFFORT_N = 20.0


class FrankaEffortControl:
    """Convert commands to bounded actuator efforts in a fixed joint order."""

    def __init__(self, robot, *, controlled_benchmark: bool = False):
        self.robot = robot
        self.joint_ids, joint_names = robot.find_joints(EFFORT_JOINT_NAMES, preserve_order=True)
        if joint_names != EFFORT_JOINT_NAMES:
            raise RuntimeError(f"Expected effort joints {EFFORT_JOINT_NAMES}, got {joint_names}")
        self.arm_joint_ids = self.joint_ids[:7]
        self.limits = robot.data.joint_effort_limits.torch[:, self.joint_ids].clone()
        if not torch.isfinite(self.limits).all() or not (self.limits > 0).all():
            raise RuntimeError(f"Effort limits must be finite and positive: {self.limits}")

        self.lower = -self.limits
        self.upper = self.limits.clone()
        if controlled_benchmark:
            self.lower[:, :7] *= BENCHMARK_ARM_EFFORT_FRACTION
            self.upper[:, :7] *= BENCHMARK_ARM_EFFORT_FRACTION
            self.lower[:, 7].clamp_(min=-BENCHMARK_CLOSING_EFFORT_N)
            self.upper[:, 7].clamp_(max=BENCHMARK_OPENING_EFFORT_N)

    def apply(self, command: torch.Tensor) -> torch.Tensor:
        """Clip the composed command and send the bounded efforts to the actuators."""
        if command.shape != self.limits.shape:
            raise ValueError(f"Expected effort shape {tuple(self.limits.shape)}, got {tuple(command.shape)}")
        if not torch.isfinite(command).all():
            raise ValueError("Effort command contains NaN or infinity")
        applied = torch.clamp(command, min=self.lower, max=self.upper)
        self.robot.actuators.target_command.set_effort_index(value=applied, joint_ids=self.joint_ids)
        return applied

    def apply_normalized(self, action: torch.Tensor) -> torch.Tensor:
        """Scale a policy action in [-1, 1]^8 to physical efforts and apply it."""
        if action.shape != self.limits.shape:
            raise ValueError(f"Expected action shape {tuple(self.limits.shape)}, got {tuple(action.shape)}")
        return self.apply(action.clamp(-1.0, 1.0) * self.limits)
