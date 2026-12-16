"""Plan/run paired A-C evaluations and evaluate saved D milestone checkpoints."""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from franka_impedance.cfg.benchmark_training import BENCHMARK_DIR
from franka_impedance.rl.protocol import (
    build_jobs,
    checkpoint_identity,
    load_protocol,
    summarize,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--direct-checkpoint", type=Path, nargs="+", default=[])
    parser.add_argument("--residual-checkpoint", type=Path, nargs="+", default=[])
    parser.add_argument(
        "--controllers",
        nargs="+",
        choices=["classical", "integral_impedance", "adaptive_payload", "direct_rl", "residual_on", "residual_off"],
        default=["classical", "direct_rl", "residual_on", "residual_off"],
    )
    parser.add_argument("--conditions", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--num-envs", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--resume-output",
        type=Path,
        help="Continue an existing suite without overwriting completed jobs.",
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Label partial-budget checkpoints as preliminary.",
    )
    parser.add_argument(
        "--direct-training-episode-horizon-s",
        type=float,
        help="Verify Direct RL checkpoints trained with an ablated horizon (evaluation stays 12s).",
    )
    args = parser.parse_args()
    if (
        args.direct_training_episode_horizon_s is not None
        and args.direct_training_episode_horizon_s <= 0
    ):
        parser.error("--direct-training-episode-horizon-s must be positive.")
    manifest = load_protocol()
    if args.resume_output and args.output:
        parser.error("Use --output or --resume-output, not both.")
    if args.conditions and any(
        c not in manifest["evaluation"]["conditions"] for c in args.conditions
    ):
        parser.error(
            "Unknown condition; choose from "
            + ", ".join(manifest["evaluation"]["conditions"])
        )
    if any(v is not None and v < 1 for v in (args.episodes, args.num_envs)):
        parser.error("Episode and environment counts must be positive.")
    if len(set(args.controllers)) != len(args.controllers) or (
        args.seeds and len(set(args.seeds)) != len(args.seeds)
    ):
        parser.error("Controllers and seeds must be unique.")
    try:
        if args.resume_output:
            existing = json.loads(
                (args.resume_output / "suite.json").read_text(encoding="utf-8")
            )
            if any(
                existing["manifest"][section] != manifest[section]
                for section in ("training", "shared_control", "evaluation")
            ):
                parser.error("Saved suite manifest differs from the current protocol.")
            jobs = existing["jobs"]
            for job in jobs:
                if job.get("checkpoint"):
                    method = (
                        "residual_rl"
                        if job["controller"].startswith("residual")
                        else "direct_rl"
                    )
                    identity = checkpoint_identity(
                        job["checkpoint"],
                        method,
                        allow_partial=existing["preliminary"],
                        training_episode_horizon_s=(
                            args.direct_training_episode_horizon_s
                            if method == "direct_rl"
                            else None
                        ),
                    )
                    if identity["sha256"] != job["checkpoint_sha256"]:
                        parser.error(
                            "A checkpoint changed since the saved suite was planned."
                        )
        else:
            jobs = None
        checkpoints = {
            method: [
                checkpoint_identity(
                    p,
                    method,
                    allow_partial=args.allow_partial,
                    training_episode_horizon_s=(
                        args.direct_training_episode_horizon_s
                        if method == "direct_rl"
                        else None
                    ),
                )
                for p in paths
            ]
            for method, paths in [
                ("direct_rl", args.direct_checkpoint),
                ("residual_rl", args.residual_checkpoint),
            ]
        }
        if jobs is None:
            jobs = build_jobs(
                manifest,
                args.controllers,
                checkpoints,
                conditions=args.conditions,
                seeds=args.seeds,
                episodes=args.episodes,
                num_envs=args.num_envs,
            )
    except (ValueError, OSError) as error:
        parser.error(str(error))
    output = (
        args.resume_output
        or args.output
        or BENCHMARK_DIR
        / "evaluations"
        / (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid4().hex[:8]
        )
    )
    if not args.resume_output:
        output.mkdir(parents=True, exist_ok=False)
        (output / "suite.json").write_text(
            json.dumps(
                dict(
                    manifest=manifest,
                    jobs=jobs,
                    preliminary=args.allow_partial,
                    direct_training_executed=False,
                ),
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    results = []
    batches = {}
    for job in jobs:
        job_path = output / (job["id"] + ".job.json")
        metrics = output / (job["id"] + ".json")
        job_path.write_text(json.dumps(job, indent=2) + "\n", encoding="utf-8")
        if args.plan_only:
            continue
        if metrics.exists():
            result = json.loads(metrics.read_text(encoding="utf-8"))
            if result["job"] != job:
                raise ValueError("Existing job differs from the suite: " + job["id"])
            continue
        group = "residual" if job["controller"].startswith("residual") else "direct"
        batches.setdefault(group, []).append(
            dict(job=str(job_path.resolve()), metrics=str(metrics.resolve()))
        )
    for group, entries in batches.items():
        batch_path = output / f"{group}.batch.json"
        batch_path.write_text(json.dumps(entries, indent=2) + "\n", encoding="utf-8")
        command = [
            sys.executable,
            "-u",
            str(Path(__file__).with_name("run_benchmark_evaluation.py")),
            "--batch",
            str(batch_path.resolve()),
            "--viz",
            "none",
            "--device",
            args.device,
        ]
        print(f"Running {group} batch: {len(entries)} jobs", flush=True)
        # Save failure evidence and stop before publishing a misleading summary.
        with (output / (group + ".log")).open("a", encoding="utf-8") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not args.plan_only:
        results = [
            json.loads((output / (job["id"] + ".json")).read_text(encoding="utf-8"))
            for job in jobs
        ]
        summarize(results, output)
    print(
        f"Controlled benchmark {'plan' if args.plan_only else 'results'}: {output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
