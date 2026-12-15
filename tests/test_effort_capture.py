"""Verify that validation records the applied tensor and restores recorder state."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from franka_impedance.diagnostics.effort_capture import AppliedEffortCapture
from franka_impedance.rl.evaluation import EvaluationCapture


class AppliedEffortCaptureTests(unittest.TestCase):
    def test_benchmark_statistics_keep_terminal_correction_and_exclude_inactive_env(
        self,
    ):
        env = SimpleNamespace(
            num_envs=2,
            device="cpu",
            control=SimpleNamespace(
                lower=torch.full((2, 8), -1.0), upper=torch.ones(2, 8)
            ),
            applied_residual=torch.ones(2, 8),
        )
        capture = EvaluationCapture(env)
        capture.active = torch.tensor([True, False])
        applied = torch.full((2, 8), 0.5)
        capture.capture_effort(applied, applied)
        applied.zero_()
        env.applied_residual.zero_()  # auto-reset must not erase terminal evidence
        capture.capture_step(
            None, None, torch.tensor([2.0, 100.0]), torch.tensor([3.0, 100.0])
        )
        self.assertEqual(capture.effort.result()["mean"], [0.5] * 8)
        self.assertEqual(capture.contact.result()["mean"], [2.0, 3.0])
        self.assertEqual(capture.nonzero_residual_steps, 1)

    def test_capture_is_pre_reset_copy(self):
        previous = object()
        env = SimpleNamespace(step_recorder=previous)
        applied = torch.tensor([[2.0, -3.0]])
        with AppliedEffortCapture(env) as capture:
            self.assertIs(env.step_recorder, capture)
            capture.capture_effort(torch.zeros_like(applied), applied)
            applied.zero_()
            self.assertEqual(capture.applied.tolist(), [[2.0, -3.0]])
        self.assertIs(env.step_recorder, previous)


if __name__ == "__main__":
    unittest.main()
