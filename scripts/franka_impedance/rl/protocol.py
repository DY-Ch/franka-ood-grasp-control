"""Simulator-independent job planning, paired-sample checks and summary export."""

import csv
import json
import math
from hashlib import sha256
from pathlib import Path

from franka_impedance.cfg.benchmark_training import BENCHMARK_DIR
from franka_impedance.envs.object_properties import validate_range, sample_properties


def load_protocol():
    manifest = json.loads((BENCHMARK_DIR / "config.json").read_text(encoding="utf-8"))
    train = manifest["training"]["object_properties"]
    for name, condition in manifest["evaluation"]["conditions"].items():
        for prop, field in (
            ("mass_kg", "mass_range_kg"),
            ("friction", "friction_range"),
        ):
            bounds = condition[field]
            validate_range(field, bounds)
            support = train[prop]["range"]
            if prop in condition.get("held_out_properties", []):
                if not (bounds[1] < support[0] or support[1] < bounds[0]):
                    raise ValueError(
                        f"{name}: claimed held-out {prop} overlaps training support."
                    )
    return manifest


def checkpoint_identity(
    path, method, *, allow_partial=False, training_episode_horizon_s=None
):
    import torch

    path = Path(path).resolve()
    source = path.read_bytes()
    state = torch.load(path, weights_only=True, map_location="cpu")
    info = state.get("infos") or {}
    if (
        info.get("method") != method
        or not info.get("protocol_sha256")
        or not info.get("ppo")
    ):
        raise ValueError(
            f"{path}: a new controlled benchmark {method} checkpoint is required."
        )
    if state.get("iter") != info.get("completed_updates", 0) - 1:
        raise ValueError(
            f"{path}: checkpoint update metadata disagrees with runner iteration."
        )
    manifest = load_protocol()
    training = manifest["training"]
    if (
        info.get("cumulative_transitions")
        != info["completed_updates"]
        * training["num_envs"]
        * training["rollout_steps_per_env"]
    ):
        raise ValueError(f"{path}: transition count disagrees with the rollout budget.")
    if info["ppo"] != training["ppo"]:
        raise ValueError(
            f"{path}: saved PPO configuration disagrees with this protocol."
        )
    from franka_impedance.cfg.grasp_reward import VERTICAL_GRASP_COEFFICIENTS

    training_protocol = dict(training)
    if training_episode_horizon_s is not None:
        if method != "direct_rl":
            raise ValueError(
                "Training episode horizon override is only supported for direct_rl."
            )
        training_protocol["episode_horizon_s"] = float(training_episode_horizon_s)
    protocol = dict(
        training=training_protocol,
        shared_control=manifest["shared_control"],
        task_reward_coefficients=VERTICAL_GRASP_COEFFICIENTS,
    )
    expected = sha256(json.dumps(protocol, sort_keys=True).encode("utf-8")).hexdigest()
    if info["protocol_sha256"] != expected:
        raise ValueError(
            f"{path}: training protocol differs from the current manifest."
        )
    if (
        not allow_partial
        and info["cumulative_transitions"]
        < manifest["training"]["environment_transitions"]
    ):
        raise ValueError(
            f"{path}: partial checkpoint; use --allow-partial for preliminary evaluation."
        )
    return dict(path=str(path), sha256=sha256(source).hexdigest(), **info)


def build_jobs(
    manifest,
    controllers,
    checkpoints,
    *,
    conditions=None,
    seeds=None,
    episodes=None,
    num_envs=None,
):
    settings = manifest["evaluation"]
    residual = manifest["training"]["residual_rl"]
    jobs = []
    for condition in conditions or settings["conditions"]:
        ranges = settings["conditions"][condition]
        for seed in seeds or settings["seeds"]:
            for controller in controllers:
                method = (
                    "residual_rl"
                    if controller.startswith("residual")
                    else "classical"
                    if controller in ("classical", "integral_impedance", "adaptive_payload")
                    else controller
                )
                sources = (
                    checkpoints.get(method, []) if method != "classical" else [None]
                )
                if not sources:
                    raise ValueError(
                        f"{controller} requires a controlled benchmark checkpoint."
                    )
                for index, checkpoint in enumerate(sources):
                    label = f"{condition}-seed{seed}-{controller}-{index:02d}"
                    jobs.append(
                        dict(
                            id=label,
                            controller=controller,
                            condition=condition,
                            seed=seed,
                            mass_range_kg=ranges["mass_range_kg"],
                            friction_range=ranges["friction_range"],
                            held_out_properties=ranges.get("held_out_properties", []),
                            episodes=episodes or settings["episodes_per_seed"],
                            num_envs=num_envs or settings["num_envs"],
                            episode_seconds=12,
                            checkpoint=checkpoint["path"] if checkpoint else None,
                            checkpoint_sha256=checkpoint["sha256"]
                            if checkpoint
                            else None,
                            training_transitions=checkpoint["cumulative_transitions"]
                            if checkpoint
                            else None,
                            residual_settings={
                                "residual_arm_scale": residual["arm_scale"],
                                "residual_finger_effort_n": residual["finger_effort_n"],
                                "residual_cost": residual["active_residual_cost"],
                                **(
                                    {
                                        k: checkpoint["environment"][k]
                                        for k in (
                                            "base_controller",
                                            "history_steps",
                                            "history_stride",
                                            "directional_safety_gate",
                                            "max_downward_force_n",
                                        )
                                        if k in checkpoint["environment"]
                                    }
                                    if checkpoint and isinstance(checkpoint.get("environment"), dict)
                                    else {}
                                ),
                            },
                        )
                    )
    return jobs


def summarize(results, directory):
    """Reject mismatched episodes and pool counts (including multiple checkpoints)."""
    paired = {}
    groups = {}
    seen = set()
    for result in results:
        job = result["job"]
        result_key = (
            job["condition"],
            job["seed"],
            job["controller"],
            job.get("checkpoint_sha256"),
        )
        if result_key in seen:
            raise ValueError(f"Duplicate evaluation job: {job['id']}.")
        seen.add(result_key)
        if "controller" in result and (
            result["controller"] != job["controller"]
            or not result["controlled_benchmark"]
        ):
            raise ValueError(f"Wrong controller or actuation mode in {job['id']}.")
        samples = [
            (r["environment"], r["episode"], r["mass_kg"], r["friction"])
            for r in result["episode_results"]
        ]
        pair_key = (job["condition"], job["seed"])
        if pair_key in paired and paired[pair_key] != samples:
            raise ValueError(f"Unpaired property samples in {job['id']}.")
        paired[pair_key] = samples
        if len(samples) != job["episodes"] or len({r[:2] for r in samples}) != len(
            samples
        ):
            raise ValueError(f"Missing or duplicate episode IDs in {job['id']}.")
        if "mass_range_kg" in job:
            import torch

            ids = torch.tensor([row[0] for row in samples])
            numbers = torch.tensor([row[1] for row in samples])
            mass, friction = sample_properties(
                job["seed"], ids, numbers, job["mass_range_kg"], job["friction_range"]
            )
            expected = list(zip(mass.tolist(), friction.tolist(), strict=True))
            if [(r[2], r[3]) for r in samples] != expected:
                raise ValueError(
                    f"Property samples disagree with canonical draw IDs in {job['id']}."
                )
            expected_ids = [
                (i, episode)
                for i in range(job["num_envs"])
                for episode in range(
                    (job["episodes"] + job["num_envs"] - 1 - i) // job["num_envs"]
                )
            ]
            if [r[:2] for r in samples] != expected_ids:
                raise ValueError(f"Wrong episode quotas or indices in {job['id']}.")
            for prefix in ("contact_verified", "geometric"):
                count = sum(r[prefix + "_success"] for r in result["episode_results"])
                if count != result[prefix + "_successes"]:
                    raise ValueError(f"Inconsistent success counts in {job['id']}.")
            expected_steps = sum(row["steps"] for row in result["episode_results"])
            if any(
                result[field]["samples"] != expected_steps
                for field in ("effort_statistics", "contact_statistics")
            ):
                raise ValueError(f"Incomplete pre-reset sampling in {job['id']}.")
            if job["controller"] == "residual_off" and result.get(
                "nonzero_residual_environment_steps", 0
            ):
                raise ValueError(
                    f"Nonzero correction in Residual OFF result {job['id']}."
                )
        identity = result.get("checkpoint")
        if job.get("checkpoint_sha256") != (identity["sha256"] if identity else None):
            raise ValueError(f"Checkpoint changed after planning {job['id']}.")
        key = (job["condition"], job["controller"], job.get("checkpoint_sha256"))
        group = groups.setdefault(
            key,
            dict(
                condition=key[0],
                controller=key[1],
                checkpoint_sha256=key[2],
                training_transitions=job.get("training_transitions"),
                episodes=0,
                contact_verified_successes=0,
                geometric_successes=0,
                seeds=[],
            ),
        )
        for field in ("episodes", "contact_verified_successes", "geometric_successes"):
            group[field] += result[field]
        group["seeds"].append(job["seed"])
        for field in ("effort_statistics", "contact_statistics"):
            if field not in result:
                continue
            incoming = result[field]
            merged = group.setdefault(
                field,
                dict(
                    samples=0,
                    mean=[0.0] * len(incoming["mean"]),
                    mean_abs=[0.0] * len(incoming["mean"]),
                    rms=[0.0] * len(incoming["mean"]),
                    min=incoming["min"][:],
                    max=incoming["max"][:],
                ),
            )
            before, count = merged["samples"], incoming["samples"]
            total = before + count
            for i in range(len(merged["mean"])):
                for metric in ("mean", "mean_abs"):
                    merged[metric][i] = (
                        before * merged[metric][i] + count * incoming[metric][i]
                    ) / total
                merged["rms"][i] = math.sqrt(
                    (before * merged["rms"][i] ** 2 + count * incoming["rms"][i] ** 2)
                    / total
                )
                merged["min"][i] = min(merged["min"][i], incoming["min"][i])
                merged["max"][i] = max(merged["max"][i], incoming["max"][i])
            merged["samples"] = total
    rows = list(groups.values())
    for row in rows:
        for metric in ("contact_verified", "geometric"):
            row[f"{metric}_success_rate"] = row[f"{metric}_successes"] / row["episodes"]
    directory = Path(directory)
    ablations = paired_ablation(results)
    (directory / "residual_ablation.json").write_text(
        json.dumps(ablations, indent=2) + "\n", encoding="utf-8"
    )
    (directory / "summary.json").write_text(
        json.dumps(rows, indent=2) + "\n", encoding="utf-8"
    )
    if rows:
        flat_rows = []
        for row in rows:
            flat = {
                key: value
                for key, value in row.items()
                if not key.endswith("_statistics")
            }
            for field, labels in [
                (
                    "effort_statistics",
                    [f"arm_joint{i}_nm" for i in range(1, 8)] + ["driven_finger_n"],
                ),
                ("contact_statistics", ["left_cube_normal_n", "right_cube_normal_n"]),
            ]:
                if field in row:
                    flat[field + "_samples"] = row[field]["samples"]
                    for metric in ("mean", "mean_abs", "rms", "min", "max"):
                        for label, value in zip(
                            labels, row[field][metric], strict=True
                        ):
                            flat[label + "_" + metric] = value
            flat_rows.append(flat)
        with (directory / "summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(flat_rows[0]))
            writer.writeheader()
            writer.writerows(flat_rows)
    return rows


def paired_ablation(results):
    """Count paired ON-only/OFF-only successes; never mix different weights."""
    pairs = {}
    for result in results:
        job = result["job"]
        if job["controller"] in ("residual_on", "residual_off"):
            key = (job["condition"], job.get("checkpoint_sha256"), job["seed"])
            pairs.setdefault(key, {})[job["controller"]] = result["episode_results"]
    totals = {}
    for (condition, digest, seed), modes in pairs.items():
        if len(modes) != 2:
            continue
        on, off = modes["residual_on"], modes["residual_off"]
        if [(r["environment"], r["episode"]) for r in on] != [
            (r["environment"], r["episode"]) for r in off
        ]:
            raise ValueError("Residual ON/OFF episode IDs differ.")
        row = totals.setdefault(
            (condition, digest),
            dict(
                condition=condition,
                checkpoint_sha256=digest,
                episodes=0,
                both_success=0,
                on_only=0,
                off_only=0,
                neither_success=0,
                seeds=[],
            ),
        )
        row["seeds"].append(seed)
        for a, b in zip(on, off, strict=True):
            success_a, success_b = (
                a["contact_verified_success"],
                b["contact_verified_success"],
            )
            field = (
                "both_success"
                if success_a and success_b
                else "on_only"
                if success_a
                else "off_only"
                if success_b
                else "neither_success"
            )
            row[field] += 1
            row["episodes"] += 1
    return list(totals.values())
