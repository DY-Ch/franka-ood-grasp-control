"""Check cumulative budgets, strict resume validation and actor state restoration."""

import argparse
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from franka_impedance.cfg.benchmark_training import (
    BENCHMARK_DIR,
    BenchmarkTraining,
    select_training,
)
from franka_impedance.rl.benchmark import _resume_state
from franka_impedance.rl.ppo import load_actor


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.manifest = json.loads((BENCHMARK_DIR / "config.json").read_text())

    def test_cumulative_one_two_four_budgets(self):
        for multiplier, start, target in [(1, 0, 300), (2, 300, 600), (4, 600, 1200)]:
            cfg = BenchmarkTraining(self.manifest, "direct_rl", multiplier, None)
            self.assertEqual((cfg.start_updates, cfg.target_updates), (start, target))
            self.assertEqual(cfg.transitions(target), 2457600 * multiplier)
            self.assertTrue(cfg.is_checkpoint_update(target))
            self.assertFalse(cfg.is_checkpoint_update(start))

    def test_residual_resume_accepts_interruption_rejects_protocol_and_bad_iter(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.pt"
            info = dict(
                method="residual_rl",
                budget_multiplier=1,
                completed_updates=50,
                cumulative_transitions=409600,
                run_id="parent",
                protocol_sha256="digest",
            )
            state = dict(
                iter=49,
                infos=info,
                actor_state_dict={},
                critic_state_dict={},
                optimizer_state_dict={},
            )
            torch.save(state, path)
            args = SimpleNamespace(controlled_benchmark=True, resume=path)
            cfg = select_training(argparse.ArgumentParser(), args, "residual_rl")
            self.assertEqual((cfg.start_updates, cfg.run_updates), (50, 250))
            loaded, parent = _resume_state(path, cfg, "digest")
            self.assertEqual(parent["run_id"], "parent")
            self.assertEqual(len(parent["sha256"]), 64)
            with self.assertRaises(ValueError):
                _resume_state(path, cfg, "changed")
            state["iter"] = 50
            torch.save(state, path)
            with self.assertRaises(ValueError):
                _resume_state(path, cfg, "digest")

    def test_actor_loader_restores_normalizer_and_uses_saved_widths(self):
        actor = Mock()
        actor_state = {
            "mlp.0.weight": torch.zeros(256, 58),
            "mlp.2.weight": torch.zeros(128, 256),
            "mlp.4.weight": torch.zeros(64, 128),
            "mlp.6.weight": torch.zeros(8, 64),
            "obs_normalizer._mean": torch.ones(58),
        }
        runner = SimpleNamespace(get_inference_policy=lambda device: actor)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actor.pt"
            torch.save(
                dict(
                    actor_state_dict=actor_state,
                    infos={"ppo": self.manifest["training"]["ppo"]},
                ),
                path,
            )
            with patch(
                "franka_impedance.rl.ppo.make_runner", return_value=runner
            ) as make:
                self.assertIs(
                    load_actor(SimpleNamespace(device="cpu"), path, 123), actor
                )
                self.assertEqual(make.call_args.kwargs["hidden_dims"], (256, 128, 64))
                self.assertEqual(
                    make.call_args.kwargs["benchmark_ppo"],
                    self.manifest["training"]["ppo"],
                )
                restored = actor.load_state_dict.call_args.args[0]
                torch.testing.assert_close(
                    restored["obs_normalizer._mean"], torch.ones(58)
                )
                actor.eval.assert_called_once()


if __name__ == "__main__":
    unittest.main()
