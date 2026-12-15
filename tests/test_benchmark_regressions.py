"""Reward parity and gate boundaries using production methods without a simulator."""

import ast
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
from unittest.mock import Mock

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from franka_impedance.controllers.residual_effort import compose_residual_action
from franka_impedance.controllers.effort_control import (
    FrankaEffortControl,
    EFFORT_JOINT_NAMES,
)


def load_class(filename, name, namespace):
    source = ROOT / "scripts/franka_impedance/envs" / filename
    tree = ast.parse(source.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"),
        namespace,
    )
    return namespace[name]


def subjects():
    math = types.ModuleType("isaaclab.utils.math")
    # All reward fixtures use a 180-degree X rotation (downward Z).
    math.quat_apply = lambda q, v: v * v.new_tensor([1, -1, -1])
    with patch.dict(sys.modules, {"isaaclab.utils.math": math}):
        import importlib.util

        path = ROOT / "scripts/franka_impedance/envs/grasp_rewards.py"
        spec = importlib.util.spec_from_file_location("reward_test_subject", path)
        rewards = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rewards)
    ns = dict(
        torch=torch,
        DirectRLEnv=object,
        DirectGraspCfg=object,
        ResidualGraspCfg=object,
        VERTICAL_GRASP_PROFILE="vertical_grasp",
        grasp_reward=rewards.grasp_reward,
        quat_apply=math.quat_apply,
        OPENING_EFFORT_N=1.05,
        CLOSING_EFFORT_N=17.5,
        compose_residual_action=compose_residual_action,
    )
    direct = load_class("direct_rl_env.py", "DirectGraspEnv", ns)
    residual = load_class("residual_rl_env.py", "ResidualGraspEnv", ns)
    return direct, residual


def fixture(cls):
    env = object.__new__(cls)
    env.num_envs = 3
    env.cfg = types.SimpleNamespace(
        training_reward_profile="vertical_grasp",
        residual_cost=0.002,
        residual_enabled=True,
        arm_effort_scale=0.5,
        residual_arm_scale=0.02,
        residual_finger_effort_n=2,
    )
    env.actions = torch.tensor([[0.0, 0, 0, 0, 0, 0, 0, -1]]).expand(3, -1).clone()
    env.step_dt = 1 / 120
    env.clearance = torch.tensor([0.0, 0.11, 0.12])
    env.reset_terminated = torch.tensor([False, True, True])
    env.episodes = types.SimpleNamespace(
        above_steps=torch.tensor([0, 60, 60]),
        hold_steps=60,
        elapsed_steps=torch.tensor([485, 486, 486]),
    )
    env.grasp_hold_steps = torch.tensor([0, 59, 0])
    fields = dict(
        ee_pose_b=torch.tensor([[0.0, 0, 0, 0, 1, 0, 0]]).expand(3, -1),
        object_pose_b=torch.zeros(3, 7),
        gripper_width=torch.full((3, 1), 0.05),
    )
    env.observations = types.SimpleNamespace(read=lambda: fields)
    env.cube_sensors = [torch.tensor([0.0, 1.0, 0.5]), torch.tensor([0.0, 2.0, 3.0])]
    env.contact_force = lambda sensor: sensor
    env.extras = {}
    env.finger_body_ids = [0, 1]
    env.robot = types.SimpleNamespace(
        data=types.SimpleNamespace(
            body_link_pose_w=types.SimpleNamespace(torch=torch.zeros(3, 2, 7))
        )
    )
    env.pad_offset = torch.zeros(3)
    cube = types.SimpleNamespace(
        data=types.SimpleNamespace(
            root_link_pose_w=types.SimpleNamespace(torch=torch.zeros(3, 7)),
            root_link_vel_w=types.SimpleNamespace(torch=torch.zeros(3, 6)),
        )
    )
    env.scene = {"object": cube}
    env.anchor_xy = torch.zeros(3, 2)
    env.step_recorder = None
    env.controller = types.SimpleNamespace(
        settle_steps=36,
        ready=torch.ones(3, dtype=torch.bool),
        act=lambda: env.actions.clone(),
    )
    env.residual_actions = torch.ones(3, 8)
    env.applied_residual = torch.zeros(3, 8)
    env.baseline_actions = torch.zeros(3, 8)
    env.gripper_opening_n, env.gripper_closing_n = 20.0, 35.0
    return env


class BenchmarkRewardTests(unittest.TestCase):
    def test_guard_uses_both_fingers_and_two_step_velocity_prediction(self):
        direct, _ = subjects()
        env = object.__new__(direct)
        env.actions = torch.zeros(3, 8)
        env.actions[:, 7] = -1
        env.physics_dt = 1 / 120
        env.cfg = types.SimpleNamespace(
            arm_effort_scale=0.5,
            controlled_benchmark=True,
            gripper_active_braking=False,
            gravity_compensation=True,
            joint_damping=0.0,
        )
        limits = torch.tensor([[87.0] * 4 + [12.0] * 3 + [70.0]]).expand(3, -1)
        positions = torch.zeros(3, 9)
        positions[:, 7:] = torch.tensor(
            [[0.001, 0.003], [0.003, 0.003], [0.002, 0.002]]
        )
        velocities = torch.zeros_like(positions)
        velocities[0, 7] = -0.12
        velocities[1, 8] = -0.12
        data = types.SimpleNamespace(
            joint_effort_limits=types.SimpleNamespace(torch=limits),
            joint_pos=types.SimpleNamespace(torch=positions),
            joint_vel=types.SimpleNamespace(torch=velocities),
            joint_pos_limits=types.SimpleNamespace(
                torch=torch.tensor([0.0, 0.04]).expand(3, 9, 2)
            ),
            gravity_compensation_forces=types.SimpleNamespace(
                torch=torch.full((3, 7), 100.0)
            ),
        )
        env.robot = types.SimpleNamespace(
            data=data,
            find_joints=lambda *a, **k: (list(range(8)), EFFORT_JOINT_NAMES),
            actuators=types.SimpleNamespace(target_command=Mock()),
        )
        env.control = FrankaEffortControl(env.robot, controlled_benchmark=True)
        env.finger_joint_ids = [7, 8]
        env.gripper_opening_n, env.gripper_closing_n = 20.0, 35.0
        env.step_recorder = None
        env._apply_action()
        applied = env.robot.actuators.target_command.set_effort_index.call_args.kwargs[
            "value"
        ]
        torch.testing.assert_close(applied[:, :7], limits[:, :7] * 0.5)
        torch.testing.assert_close(applied[:, 7], torch.tensor([0.0, -17.5, -35.0]))

    def test_same_task_reward_and_strict_contact_window(self):
        direct, residual = subjects()
        first, second = fixture(direct), fixture(residual)
        del first.controller  # Direct has no impedance controller in production.
        # Both have the same physical state and command; only residual regularization differs.
        second.applied_residual.fill_(0.5)
        reward = first._get_rewards()
        learning = second._get_rewards()
        torch.testing.assert_close(reward, second.extras["task_reward"])
        torch.testing.assert_close(learning, reward - (0.002 / 120) * 0.25)
        self.assertEqual(first.extras["grasp_success"].tolist(), [False, True, False])
        self.assertTrue(torch.isfinite(learning).all())

    def test_penalty_uses_action_gate_before_physics_increments_clock(self):
        _, residual = subjects()
        env = fixture(residual)
        env.episodes.elapsed_steps.fill_(485)
        env._pre_physics_step(torch.ones(3, 8))
        env.episodes.elapsed_steps += 1
        env._get_rewards()
        self.assertEqual(torch.count_nonzero(env.extras["residual_penalty"]), 0)
        env._pre_physics_step(torch.ones(3, 8))
        env.episodes.elapsed_steps += 1
        env._get_rewards()
        torch.testing.assert_close(
            env.extras["residual_penalty"], torch.full((3,), 0.002 / 120)
        )

    def test_off_has_zero_correction_even_with_nonzero_policy(self):
        _, residual = subjects()
        env = fixture(residual)
        env.cfg.residual_enabled = False
        env.episodes.elapsed_steps.fill_(600)
        env._pre_physics_step(torch.ones(3, 8))
        self.assertEqual(torch.count_nonzero(env.applied_residual), 0)
        torch.testing.assert_close(env.actions, env.baseline_actions.clamp(-1, 1))


if __name__ == "__main__":
    unittest.main()
