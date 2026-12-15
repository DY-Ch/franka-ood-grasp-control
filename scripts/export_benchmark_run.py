"""Archive a completed benchmark run's configuration, checkpoint identities and curve."""

import argparse
import csv
import json
import re
import shutil
from hashlib import sha256
from pathlib import Path


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--training-log", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads((args.run / "run_config.json").read_text(encoding="utf-8"))
    progress = json.loads((args.run / "progress.json").read_text(encoding="utf-8"))
    if progress["completed_updates"] != cfg["target_updates"]:
        raise ValueError("Only completed benchmark budgets can be archived.")
    checkpoints = []
    for path in sorted(args.run.glob("transitions_*.pt")):
        state = torch.load(path, weights_only=True, map_location="cpu")
        info = state["infos"]
        if state["iter"] != info["completed_updates"] - 1:
            raise ValueError("Checkpoint iteration disagrees with cumulative updates.")
        if (
            info["protocol_sha256"] != cfg["protocol_sha256"]
            or info["run_id"] != cfg["run_id"]
        ):
            raise ValueError("Checkpoint does not belong to this protocol and run.")
        for key in ("actor_state_dict", "critic_state_dict"):
            if not all(torch.isfinite(value).all() for value in state[key].values()):
                raise ValueError(
                    "Checkpoint contains nonfinite model parameters or normalizers."
                )
        for values in state["optimizer_state_dict"]["state"].values():
            for value in values.values():
                if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                    raise ValueError("Checkpoint contains nonfinite optimizer state.")
        checkpoints.append(
            dict(
                path=str(path.resolve()),
                file_bytes=path.stat().st_size,
                sha256=sha256(path.read_bytes()).hexdigest(),
                completed_updates=info["completed_updates"],
                cumulative_transitions=info["cumulative_transitions"],
                protocol_sha256=info["protocol_sha256"],
            )
        )
    if not checkpoints or checkpoints[-1]["completed_updates"] != cfg["target_updates"]:
        raise ValueError("The final checkpoint is missing.")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in ("run_config.json", "progress.json"):
        shutil.copyfile(args.run / name, args.output / name)
    runtime_diff = args.run / "git" / "IsaacLab.diff"
    if runtime_diff.is_file():
        shutil.copyfile(runtime_diff, args.output / "runtime_isaaclab.diff")
    (args.output / "checkpoints.json").write_text(
        json.dumps(checkpoints, indent=2) + "\n", encoding="utf-8"
    )
    if args.training_log:
        raw = args.training_log.read_bytes()
        source = raw.decode(
            "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8",
            errors="replace",
        )
        source = re.sub(r"\x1b\[[0-9;]*m", "", source)
        sections = re.split(r"Learning iteration\s+(\d+)/\d+", source)[1:]
        rows = []
        fields = dict(
            cumulative_transitions="Total steps",
            value_loss="Mean value loss",
            surrogate_loss="Mean surrogate loss",
            entropy_loss="Mean entropy loss",
            action_std="Mean action std",
            task_reward="Benchmark/task_reward_mean",
        )
        if cfg.get("method") == "residual_rl":
            fields["residual_penalty"] = "Benchmark/residual_penalty_mean"
        for index, block in zip(sections[::2], sections[1::2], strict=True):
            row = dict(completed_updates=int(index) + 1)
            for key, label in fields.items():
                match = re.search(re.escape(label) + r":\s*([-+\d.eE]+)", block)
                if not match:
                    raise ValueError("Incomplete training log at update " + index)
                row[key] = float(match.group(1))
            row["cumulative_transitions"] = int(row["cumulative_transitions"])
            rows.append(row)
        if len(rows) != cfg["target_updates"] - cfg["completed_updates"]:
            raise ValueError("Training log update count disagrees with the run budget.")
        with (args.output / "training.csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    print(f"Archived {len(checkpoints)} finite checkpoints to {args.output}")


if __name__ == "__main__":
    main()
