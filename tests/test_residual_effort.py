"""Residual action composition, directional safety gate, and Phase 3 history buffer."""

import ast
import sys
import types
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from franka_impedance.controllers.residual_effort import (
    apply_directional_safety_gate,
    compose_residual_action,
)
from franka_impedance.rl.protocol import build_jobs, load_protocol


def load_residual_env_class():
    source = ROOT / "scripts/franka_impedance/envs/residual_rl_env.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ResidualGraspEnv"
    )
    ns = dict(
        torch=torch,
        OPENING_EFFORT_N=1.05,
        CLOSING_EFFORT_N=17.5,
        DirectGraspEnv=object,
        ResidualGraspCfg=object,
        HISTORY_FRAME_DIM=14,
        quat_apply_inverse=lambda _q, v: v,
        apply_directional_safety_gate=apply_directional_safety_gate,
        compose_residual_action=compose_residual_action,
    )
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source), "exec"), ns)
    return ns["ResidualGraspEnv"]


class ResidualEffortTests(unittest.TestCase):
    def test_zero_residual_matches_clipped_baseline(self):
        baseline = torch.tensor([[0.2, -0.4, 0.6, -0.8, 0.1, -0.2, 0.3, -1.0]])
        action = compose_residual_action(
            baseline,
            torch.zeros_like(baseline),
            arm_effort_scale=0.5,
            residual_arm_scale=0.02,
            residual_finger_effort_n=2.0,
        )
        torch.testing.assert_close(action, baseline)

    def test_residual_has_headroom_at_saturated_baseline(self):
        baseline = torch.tensor([[1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]])
        residual = torch.tensor([[-0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0]])
        action = compose_residual_action(
            baseline,
            residual,
            arm_effort_scale=0.5,
            residual_arm_scale=0.02,
            residual_finger_effort_n=2.0,
            closing_effort_n=35.0,
        )
        self.assertAlmostEqual(action[0, 0].item(), 0.98)
        self.assertAlmostEqual(action[0, 1].item(), -0.98)
        self.assertAlmostEqual(action[0, 7].item(), -37.0 / 35.0)

    def test_finger_correction_can_cross_zero_effort(self):
        baseline = torch.tensor([[0.0] * 7 + [0.5]])
        residual = torch.tensor([[0.0] * 7 + [-1.0]])
        action = compose_residual_action(
            baseline,
            residual,
            arm_effort_scale=0.5,
            residual_arm_scale=0.02,
            residual_finger_effort_n=2.0,
        )
        self.assertAlmostEqual(action[0, 7].item(), -1.475 / 17.5)

    def test_directional_safety_gate_projects_downward_force_and_preserves_grip(self):
        jac = torch.zeros((2, 3, 7))
        jac[:, 2, 2] = 1.0  # Joint 3 drives vertical z force
        jac[:, 0, 0] = 1.0  # Joint 1 drives lateral x force
        limits = torch.full((2, 8), 100.0)

        raw = torch.tensor(
            [
                [0.6, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.8],
                [-0.3, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, -0.5],
            ]
        )
        safe = apply_directional_safety_gate(
            raw,
            jac,
            limits,
            arm_effort_scale=0.5,
            residual_arm_scale=0.05,
            max_downward_force_n=2.0,
        )
        self.assertAlmostEqual(safe[0, 2].item(), -0.40, places=3)
        self.assertAlmostEqual(safe[0, 0].item(), 0.60, places=5)
        self.assertEqual(safe[0, 7].item(), 0.0)
        torch.testing.assert_close(safe[1], raw[1])

    def test_history_ring_buffer_updates_once_per_step_and_resets_cleanly(self):
        cls = load_residual_env_class()
        env = object.__new__(cls)
        env.num_envs = 2
        env.cfg = types.SimpleNamespace(history_steps=4, history_stride=2)
        env.episodes = types.SimpleNamespace(elapsed_steps=torch.tensor([0, 0]))
        env.robot = types.SimpleNamespace(data=types.SimpleNamespace(body_link_vel_w=None))
        env.controller = types.SimpleNamespace(
            ready=torch.tensor([True, True]),
            payload_force_n=torch.tensor([15.0, 0.0]),
        )
        base_pose = torch.zeros((2, 7))
        err0 = torch.tensor([[0.1, 0.0, 0.0], [0.0, 0.0, 0.0]])
        base0 = torch.zeros((2, 8))

        h0 = env._update_history_observation(base_pose, err0, base0)
        self.assertEqual(h0.shape, (2, 28))
        self.assertAlmostEqual(h0[0, 0].item(), 0.1)
        self.assertAlmostEqual(h0[0, 13].item(), 0.5)
        self.assertAlmostEqual(h0[0, 14].item(), 0.1)
        h0_repeat = env._update_history_observation(base_pose, err0 * 9.0, base0)
        torch.testing.assert_close(h0, h0_repeat)

        env.episodes.elapsed_steps = torch.tensor([1, 1])
        env._update_history_observation(base_pose, torch.tensor([[0.2, 0.0, 0.0], [0.0, 0.0, 0.0]]), base0)
        env.episodes.elapsed_steps = torch.tensor([2, 2])
        h2 = env._update_history_observation(base_pose, torch.tensor([[0.3, 0.0, 0.0], [0.0, 0.0, 0.0]]), base0)
        self.assertAlmostEqual(h2[0, 0].item(), 0.3)
        self.assertAlmostEqual(h2[0, 14].item(), 0.1)

    def test_protocol_propagates_phase3_checkpoint_environment_settings(self):
        manifest = load_protocol()
        ckpt = {
            "path": "/tmp/phase3_actor.pt",
            "sha256": "abc123",
            "cumulative_transitions": 2457600,
            "environment": {
                "base_controller": "adaptive_payload",
                "history_steps": 16,
                "history_stride": 2,
                "directional_safety_gate": True,
                "max_downward_force_n": 2.0,
            },
        }
        jobs = build_jobs(
            manifest,
            ["residual_on", "residual_off"],
            {"residual_rl": [ckpt]},
            conditions=["held_out"],
            seeds=[123],
        )
        self.assertEqual(len(jobs), 2)
        for job in jobs:
            self.assertEqual(job["residual_settings"]["base_controller"], "adaptive_payload")
            self.assertEqual(job["residual_settings"]["history_steps"], 16)
            self.assertTrue(job["residual_settings"]["directional_safety_gate"])
