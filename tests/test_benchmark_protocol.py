"""Check OOD claims, actor reconstruction, sample pairing and metric weighting."""

import copy
import json
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from franka_impedance.rl.evaluation import ChannelStatistics
from franka_impedance.rl.ppo import actor_hidden_dims
from franka_impedance.rl.protocol import (
    load_protocol,
    build_jobs,
    summarize,
    paired_ablation,
)


class ProtocolTests(unittest.TestCase):
    def test_ood_ranges_and_on_off_same_checkpoint(self):
        manifest = load_protocol()
        jobs = build_jobs(
            manifest,
            ["classical", "residual_on", "residual_off"],
            {
                "residual_rl": [
                    dict(path="same.pt", sha256="abc", cumulative_transitions=2457600)
                ]
            },
            conditions=["held_out"],
            seeds=[123],
        )
        self.assertEqual(len(jobs), 3)
        self.assertEqual(jobs[1]["checkpoint"], jobs[2]["checkpoint"])
        self.assertEqual(jobs[1]["mass_range_kg"], jobs[2]["mass_range_kg"])
        train = manifest["training"]["object_properties"]
        self.assertGreater(jobs[0]["mass_range_kg"][0], train["mass_kg"]["range"][1])
        self.assertLess(jobs[0]["friction_range"][1], train["friction"]["range"][0])

    def test_actor_shapes_from_both_legacy_and_benchmark(self):
        for dims in [(64, 64), (256, 128, 64)]:
            weights = {
                f"mlp.{2 * i}.weight": torch.empty(width, 10)
                for i, width in enumerate((*dims, 8))
            }
            self.assertEqual(actor_hidden_dims(dict(actor_state_dict=weights)), dims)

    def test_rejects_ood_claim_overlapping_training(self):
        manifest = load_protocol()
        manifest["evaluation"]["conditions"]["held_out"]["mass_range_kg"] = [1.0, 2.0]
        with patch("pathlib.Path.read_text", return_value=json.dumps(manifest)):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                load_protocol()

    def test_ablation_counts_discordant_pairs_without_mixing_weights(self):
        results = []
        for mode, values in [
            ("residual_on", [True, True, False, False]),
            ("residual_off", [True, False, True, False]),
        ]:
            results.append(
                dict(
                    job=dict(
                        condition="held_out",
                        checkpoint_sha256="same",
                        seed=123,
                        controller=mode,
                    ),
                    episode_results=[
                        dict(environment=i, episode=0, contact_verified_success=v)
                        for i, v in enumerate(values)
                    ],
                )
            )
        row = paired_ablation(results)[0]
        self.assertEqual(
            [
                row[k]
                for k in (
                    "episodes",
                    "both_success",
                    "on_only",
                    "off_only",
                    "neither_success",
                )
            ],
            [4, 1, 1, 1, 1],
        )
        results[1]["job"]["checkpoint_sha256"] = "different"
        self.assertEqual(paired_ablation(results), [])

    def test_step_weighted_statistics_exclude_no_samples(self):
        stats = ChannelStatistics(2, "cpu")
        stats.add(torch.tensor([[1.0, -2.0], [3.0, 4.0]]))
        stats.add(torch.tensor([[5.0, 0.0]]))
        result = stats.result()
        self.assertEqual(result["samples"], 3)
        self.assertEqual(result["mean"], [3.0, 2 / 3])
        self.assertEqual(result["mean_abs"], [3.0, 2.0])
        self.assertAlmostEqual(result["rms"][0], (35 / 3) ** 0.5)
        stats.add(torch.tensor([[float("nan"), 0.0]]))
        with self.assertRaises(RuntimeError):
            stats.result()

    def test_summary_rejects_unpaired_or_changed_checkpoints(self):
        first = dict(
            job=dict(
                condition="hard",
                seed=123,
                controller="classical",
                id="a",
                episodes=1,
                checkpoint_sha256=None,
            ),
            checkpoint=None,
            episodes=1,
            contact_verified_successes=1,
            geometric_successes=1,
            episode_results=[dict(environment=0, episode=0, mass_kg=1.0, friction=0.1)],
        )
        second = copy.deepcopy(first)
        second["job"]["controller"] = "residual_off"
        with tempfile.TemporaryDirectory() as directory:
            summary = summarize([first, second], directory)
            self.assertEqual(summary[0]["contact_verified_success_rate"], 1.0)
            second["episode_results"][0]["mass_kg"] = 1.2
            with self.assertRaisesRegex(ValueError, "Unpaired"):
                summarize([first, second], directory)
            second = copy.deepcopy(first)
            second["job"]["checkpoint_sha256"] = "changed"
            with self.assertRaisesRegex(ValueError, "Checkpoint changed"):
                summarize([second], directory)


if __name__ == "__main__":
    unittest.main()
