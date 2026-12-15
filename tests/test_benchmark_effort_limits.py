"""Verify benchmark actuator commands with tensors and a mock joint target."""

import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from franka_impedance.controllers.effort_control import EFFORT_JOINT_NAMES, FrankaEffortControl
from franka_impedance.controllers.residual_effort import compose_residual_action


class BenchmarkEffortLimitsTests(unittest.TestCase):
    def setUp(self):
        config_path = ROOT / "results" / "controlled_benchmark" / "config.json"
        self.settings = json.loads(config_path.read_text(encoding="utf-8"))["shared_control"]
        self.joints = list(range(8))
        self.limits = torch.tensor(
            [[87, 87, 87, 87, 12, 12, 12, 70], [60, 60, 60, 60, 8, 8, 8, 15]],
            dtype=torch.float32,
        )
        self.target = Mock()
        self.robot = SimpleNamespace(
            find_joints=Mock(return_value=(self.joints, EFFORT_JOINT_NAMES)),
            data=SimpleNamespace(joint_effort_limits=SimpleNamespace(torch=self.limits)),
            actuators=SimpleNamespace(target_command=self.target),
        )

    def test_clips_total_torque_and_finger_effort_at_actuator_target(self):
        control = FrankaEffortControl(self.robot, controlled_benchmark=True)
        motion = self.limits * 0.4
        motion[:, [1, 4]] *= -1
        motion[:, 6] = 0.0
        gravity = motion[:, :7] * 0.5
        total = motion.clone()
        total[:, :7] += gravity
        total[:, 7] = -70.0
        applied = control.apply(total)

        expected = motion.sign() * self.limits * self.settings["arm_torque_envelope_fraction_of_joint_effort_limit"]
        closing_cap = self.settings["gripper"]["max_closing_effort_n"]
        expected[:, 7] = -self.limits[:, 7].clamp(max=closing_cap)
        torch.testing.assert_close(applied, expected)
        torch.testing.assert_close(self.target.set_effort_index.call_args.kwargs["value"], expected)
        self.assertEqual(self.target.set_effort_index.call_args.kwargs["joint_ids"], self.joints)

    def test_residual_sum_is_bounded_in_both_directions(self):
        control = FrankaEffortControl(self.robot, controlled_benchmark=True)
        gripper = self.settings["gripper"]
        opening = gripper["max_opening_effort_n"]
        closing = gripper["max_closing_effort_n"]
        for direction, scale in ((1.0, opening), (-1.0, closing)):
            with self.subTest(direction=direction):
                actions = torch.zeros_like(self.limits)
                actions[:, 7] = direction
                composed = compose_residual_action(
                    actions,
                    actions,
                    arm_effort_scale=0.5,
                    residual_arm_scale=0.02,
                    residual_finger_effort_n=52.5,
                    opening_effort_n=opening,
                    closing_effort_n=closing,
                )
                # Exercise the final clamp directly with an oversized composed effort.
                composed[:, 7] *= scale
                self.assertTrue((composed[:, 7].abs() > scale).all())
                applied = control.apply(composed)
                torch.testing.assert_close(applied[:, 7], direction * self.limits[:, 7].clamp(max=scale))

    def test_legacy_mode_uses_full_physical_limits(self):
        control = FrankaEffortControl(self.robot)
        torch.testing.assert_close(control.apply(-2 * self.limits), -self.limits)
        torch.testing.assert_close(control.apply(2 * self.limits), self.limits)


if __name__ == "__main__":
    unittest.main()
