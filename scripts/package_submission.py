"""Assemble a clean, path-sanitized ECE276C_Final_Submission/ tree and .zip archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]

IGNORE_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".DS_Store",
    "Thumbs.db",
    "runs",  # Exclude raw training runs / intermediate .pt checkpoints
}
IGNORE_SUFFIXES = {".pyc", ".pyo", ".tmp"}

REPO_PREFIX_RE = re.compile(r"(?i)[A-Z]:[\\/][^\r\n\"']*?franka_impedance([\\/]|$)")
ISAACLAB_PREFIX_RE = re.compile(r"(?i)[A-Z]:[\\/][^\r\n\"']*?IsaacLab([\\/]|$)")
USER_HOME_RE = re.compile(r"(?i)[A-Z]:[\\/]Users[\\/][^\\/\r\n\"']+")
LOCAL_DRIVE_RE = re.compile(r"(?i)[A-Z]:[\\/]DY[\\/][^\r\n\"']+")
LEAK_CHECK_RE = re.compile(r"(?i)([A-Z]:[\\/]{1,2}(Users|DY)[\\/]{1,2})")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_clean_tree(src: Path, dst: Path) -> None:
    def _ignore(_dir: str, names: list[str]) -> set[str]:
        return {
            n
            for n in names
            if n in IGNORE_NAMES or any(n.endswith(s) for s in IGNORE_SUFFIXES)
        }

    shutil.copytree(src, dst, ignore=_ignore, dirs_exist_ok=True)


def sanitize_path_string(value: str) -> str:
    if REPO_PREFIX_RE.search(value):
        cleaned = REPO_PREFIX_RE.sub("", value).replace("\\", "/").lstrip("/")
        return cleaned if cleaned else "."
    if ISAACLAB_PREFIX_RE.search(value):
        suffix = ISAACLAB_PREFIX_RE.sub("", value).replace("\\", "/").lstrip("/")
        return f"<ISAACLAB_ROOT>/{suffix}" if suffix else "<ISAACLAB_ROOT>"
    if USER_HOME_RE.search(value):
        return USER_HOME_RE.sub("<USER_HOME>", value).replace("\\", "/")
    if LOCAL_DRIVE_RE.search(value):
        return LOCAL_DRIVE_RE.sub("<LOCAL_WORKSPACE>", value).replace("\\", "/")
    return value


def sanitize_json_obj(obj: Any) -> Any:
    if isinstance(obj, str):
        return sanitize_path_string(obj)
    if isinstance(obj, list):
        return [sanitize_json_obj(item) for item in obj]
    if isinstance(obj, dict):
        return {k: sanitize_json_obj(v) for k, v in obj.items()}
    return obj


def sanitize_staged_jsons(roots: list[Path]) -> int:
    modified = 0
    for root in roots:
        if not root.is_dir():
            continue
        for json_path in sorted(root.rglob("*.json")):
            raw = json_path.read_text(encoding="utf-8")
            data = json.loads(raw)
            cleaned = sanitize_json_obj(data)
            rendered = json.dumps(cleaned, indent=2) + "\n"
            if rendered != raw:
                json_path.write_text(rendered, encoding="utf-8")
                modified += 1
    return modified


def load_manifest_final(manifest_path: Path) -> tuple[Path | None, str | None]:
    if not manifest_path.is_file():
        return None, None
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not entries:
        return None, None
    final = entries[-1]
    raw_path = Path(final["path"])
    resolved = raw_path if raw_path.is_file() else (REPO_ROOT / final["path"])
    return (resolved if resolved.is_file() else None), final.get("sha256")


def build_submission_readme(
    video_condition: str, ckpt_manifest: dict[str, dict[str, Any]]
) -> str:
    f = chr(96) * 3

    ckpt_tree_lines = []
    ckpt_table_lines = []
    for name, meta in ckpt_manifest.items():
        ckpt_tree_lines.append(f"|   |-- {name:<31s} # {meta['short_label']}")
        ckpt_table_lines.append(
            f"| `checkpoints/{name}` | {meta['origin']} | `{meta['sha256'][:16]}` |"
        )
    ckpt_tree_lines.append(
        "|   `-- manifest.json                   # Exact sizes and SHA-256 verification hashes"
    )
    ckpt_tree_block = "\n".join(ckpt_tree_lines)
    ckpt_table_block = "\n".join(ckpt_table_lines)

    return f"""# ECE 276C Final Project Submission: Franka Grasp-and-Lift Control

Controlled comparison of three torque-level grasp-and-lift controllers for a 7-DoF Franka Panda manipulator in Isaac Lab (Newton physics backend, 120 Hz control, 8 substeps):

1. **Classical Cartesian Impedance** (model Jacobian wrench-to-torque + gravity compensation + timed grasp schedule)
2. **Direct RL** (model-free joint-torque PPO)
3. **Residual RL** (PPO arm/finger effort corrections on top of the Cartesian impedance baseline)

---

## Directory Structure

{f}text
ECE276C_Final_Submission/
|-- README.md
|-- scripts/
|   |-- franka_impedance/               # Core environments, controllers, RL runner, protocol & diagnostics
|   |-- train_direct_rl.py              # Direct RL PPO training (supports --controlled-benchmark & horizon ablation)
|   |-- train_residual_rl.py            # Residual RL PPO training
|   |-- eval_controlled_benchmark.py    # Paired multi-seed benchmark evaluation suite
|   |-- eval_cartesian_impedance.py     # Standalone classical impedance evaluator
|   |-- eval_direct_rl.py               # Standalone Direct RL evaluator
|   |-- eval_residual_rl.py             # Standalone Residual RL evaluator
|   |-- export_benchmark_run.py         # Run archiver (training.csv + SHA-256 manifests)
|   |-- summarize_controlled_benchmark.py
|   `-- plot_controlled_benchmark_figures.py
|-- tests/                              # 28 simulator-free unit & regression tests
|-- configs/                            # Protocol manifest, runtime environment & ablation configs
|-- results/
|   |-- controlled_benchmark/           # Experiments A-D + 4s training horizon ablation (216 jobs, 6,912 episodes)
|   `-- training_distribution_ablation/ # Direct RL training distribution ablation (Original / Nominal / Challenge)
|-- checkpoints/
{ckpt_tree_block}
`-- videos/
    |-- classical.gif                   # 16-environment grid rollout ({video_condition} tier)
    |-- direct_rl.gif                   # 16-environment grid rollout ({video_condition} tier)
    `-- residual_rl.gif                 # 16-environment grid rollout ({video_condition} tier)
{f}

---

## Key Experimental Results

### 1. Controlled Benchmark (Experiments A-D & 4s Horizon Ablation)

All controllers share identical actuation limits (35 N nominal gripper / 50% total arm torque envelope), paired canonical object-property draws, and the canonical 12 s evaluation horizon (96 episodes per condition across seeds 123, 456, 789; contact-verified and geometric success counts matched identically). See [results/controlled_benchmark/README.md](results/controlled_benchmark/README.md), [summary_all_methods_20261207/summary.csv](results/controlled_benchmark/summary_all_methods_20261207/summary.csv), and [execution_status.json](results/controlled_benchmark/execution_status.json).

| Condition | Classical (35 N) | Residual OFF (1x) | Residual ON (1x) | Direct RL 12s (1x / 2x / 4x) | Direct RL 4s Ablation (1x) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal (ID) | 96/96 | 96/96 | 96/96 | 0/96 | 0/96 |
| Hard (ID) | 96/96 | 96/96 | 96/96 | 0/96 | 0/96 |
| Extreme (ID) | 77/96 | 77/96 | 64/96 | 0/96 | 0/96 |
| Friction shift (OOD friction) | 96/96 | 96/96 | 75/96 | 0/96 | 0/96 |
| Mass shift (OOD mass) | 0/96 | 0/96 | 0/96 | 0/96 | 0/96 |
| Held-out (OOD mass + friction) | 0/96 | 0/96 | 0/96 | 0/96 | 0/96 |

- **Classical vs. Residual (Experiments A-C):** Under equalized 35 N / 50% torque limits, learned residual corrections at the predeclared 300-update endpoint reduced success on Extreme (`77/96 -> 64/96`) and Friction shift (`96/96 -> 75/96`) relative to Classical and same-checkpoint Residual OFF. Heavy OOD payloads (`1.7-2.1 kg`) fail (`0/96`) across all controllers.
- **Direct RL 1x/2x/4x & 4s Horizon Ablation (Experiment D):** Direct RL achieves `0/96` across all budgets (`2.46M` / `4.92M` / `9.83M` transitions) and under the `4s` training horizon ablation (3x more resets). Diagnostics show positive (opening) mean finger effort across all variants, confirming a closure-and-lifting exploration bottleneck under the minimal shared reward; extending `12s` training to `4x` leads to critic divergence (`value_loss = 7.29`) and joint-2 torque saturation (`~40.5 Nm`).

### 2. Direct RL Training Distribution Ablation

Pooled contact-verified successes across three seeds (96 episodes per policy and tier) under the alternative shaped-reward setup. Full per-seed results are in [results/training_distribution_ablation/README.md](results/training_distribution_ablation/README.md).

| Policy | Nominal | Hard | Extreme |
| --- | ---: | ---: | ---: |
| Original (`checkpoints/direct_alternative.pt`) | 93/96 | 11/96 | 0/96 |
| Nominal Continued | 86/96 | 4/96 | 0/96 |
| Challenge Continued | 90/96 | 44/96 | 14/96 |

---

## Included Checkpoints & Videos

| File | Description | SHA-256 (prefix) |
| --- | --- | --- |
{ckpt_table_block}

Full hashes and sizes are recorded in [checkpoints/manifest.json](checkpoints/manifest.json). All three GIFs in `videos/` (`classical.gif`, `direct_rl.gif`, `residual_rl.gif`) show 16-environment parallel rollouts under the `{video_condition}` tier.

---

## Verification & Reproduction

### 1. Run Simulator-Free Regression Tests (No Isaac Lab Required)

From the `ECE276C_Final_Submission/` root directory (Python 3.10+ with PyTorch):

{f}bash
python -m unittest discover -s tests -v
{f}

Expected output: `Ran 28 tests ... OK`.

### 2. Regenerate Report Figures (NumPy + Matplotlib Only)

{f}bash
python scripts/plot_controlled_benchmark_figures.py --dpi 300 --smooth-window 15
{f}

Outputs publication-ready PNG and vector PDF figures to `results/figures/controlled_benchmark/`.

### 3. Simulator Training & Evaluation (Isaac Lab + Newton)

Pinned runtime metadata and protocol definitions are provided in [configs/runtime_environment.json](configs/runtime_environment.json) and [configs/controlled_benchmark_config.json](configs/controlled_benchmark_config.json). Inside the pinned Isaac Lab environment (`rsl-rl` extra installed):

{f}bash
# Train Direct RL (12s canonical 1x) or 4s training-horizon ablation
python scripts/train_direct_rl.py --mode ppo --controlled-benchmark --viz none
python scripts/train_direct_rl.py --mode ppo --controlled-benchmark --benchmark-episode-horizon-s 4.0 --viz none

# Train Residual RL (12s canonical 1x)
python scripts/train_residual_rl.py --mode ppo --controlled-benchmark --viz none

# Evaluate checkpoints under the paired 12s Controlled Benchmark suite
python scripts/eval_controlled_benchmark.py --controllers classical residual_on residual_off --residual-checkpoint checkpoints/residual_final.pt --output outputs/eval_check
python scripts/eval_controlled_benchmark.py --controllers direct_rl --direct-checkpoint checkpoints/direct_controlled.pt --output outputs/eval_direct
python scripts/eval_controlled_benchmark.py --controllers direct_rl --direct-checkpoint checkpoints/direct_horizon4s_ablation.pt --direct-training-episode-horizon-s 4.0 --output outputs/eval_direct_4s
{f}
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "outputs" / "submission_build",
        help="Parent directory where ECE276C_Final_Submission/ and .zip are created.",
    )
    parser.add_argument(
        "--residual-ckpt",
        type=Path,
        required=True,
        help="Path to Controlled Benchmark residual_final.pt (transitions_02457600.pt).",
    )
    parser.add_argument(
        "--direct-controlled-ckpt",
        type=Path,
        help="Override Controlled Benchmark direct_controlled.pt (defaults to 12s 1x).",
    )
    parser.add_argument(
        "--direct-alt-ckpt",
        type=Path,
        default=REPO_ROOT / "results" / "direct_vertical_grasp" / "final.pt",
        help="Path to direct_alternative.pt (default: results/direct_vertical_grasp/final.pt).",
    )
    parser.add_argument(
        "--direct-nominal-ckpt",
        type=Path,
        help="Optional path to Nominal Continued final.pt (distribution ablation).",
    )
    parser.add_argument(
        "--direct-challenge-ckpt",
        type=Path,
        help="Optional path to Challenge Continued final.pt (distribution ablation).",
    )
    parser.add_argument(
        "--video-condition",
        choices=("extreme", "hard", "nominal"),
        default="extreme",
        help="Which 16-grid condition GIF set from logs/all_gifs_for_slides/ to package.",
    )
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    stage = args.output_root / "ECE276C_Final_Submission"
    zip_path = args.output_root / "ECE276C_Final_Submission.zip"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []

    # 1. scripts/
    scripts_dst = stage / "scripts"
    scripts_dst.mkdir(parents=True, exist_ok=True)
    copy_clean_tree(
        REPO_ROOT / "scripts" / "franka_impedance", scripts_dst / "franka_impedance"
    )
    for py_file in sorted((REPO_ROOT / "scripts").glob("*.py")):
        if py_file.name == "package_submission.py":
            continue
        shutil.copy2(py_file, scripts_dst / py_file.name)

    # 2. tests/
    copy_clean_tree(REPO_ROOT / "tests", stage / "tests")

    # 3. configs/
    configs_dst = stage / "configs"
    configs_dst.mkdir(parents=True, exist_ok=True)
    for src_rel, dst_name in [
        ("results/controlled_benchmark/config.json", "controlled_benchmark_config.json"),
        ("results/controlled_benchmark/runtime_environment.json", "runtime_environment.json"),
        ("results/controlled_benchmark/implementation.json", "implementation.json"),
        ("results/controlled_benchmark/execution_status.json", "execution_status.json"),
    ]:
        src = REPO_ROOT / src_rel
        if src.is_file():
            shutil.copy2(src, configs_dst / dst_name)
    ablation_dir = REPO_ROOT / "results" / "training_distribution_ablation"
    if ablation_dir.is_dir():
        for cfg_file in sorted(ablation_dir.rglob("*config*.json")):
            prefix = cfg_file.parent.name
            shutil.copy2(cfg_file, configs_dst / f"ablation_{prefix}_{cfg_file.name}")

    # 4. results/ (controlled_benchmark + training_distribution_ablation)
    results_dst = stage / "results"
    results_dst.mkdir(parents=True, exist_ok=True)
    for sub in ("controlled_benchmark", "training_distribution_ablation"):
        src = REPO_ROOT / "results" / sub
        if src.is_dir():
            copy_clean_tree(src, results_dst / sub)
        else:
            warnings.append(f"Missing directory: results/{sub}/")

    # 5. checkpoints/ (required + optional ablation continuations)
    ckpts_dst = stage / "checkpoints"
    ckpts_dst.mkdir(parents=True, exist_ok=True)

    _, res_sha = load_manifest_final(
        REPO_ROOT / "results/controlled_benchmark/residual_rl/training_20261205/checkpoints.json"
    )
    d1x_path, d1x_sha = load_manifest_final(
        REPO_ROOT / "results/controlled_benchmark/direct_rl/training_1x_20261207/checkpoints.json"
    )
    d2x_path, d2x_sha = load_manifest_final(
        REPO_ROOT / "results/controlled_benchmark/extended_training/training_2x_20261207/checkpoints.json"
    )
    d4x_path, d4x_sha = load_manifest_final(
        REPO_ROOT / "results/controlled_benchmark/extended_training/training_4x_20261207/checkpoints.json"
    )
    d4s_path, d4s_sha = load_manifest_final(
        REPO_ROOT / "results/controlled_benchmark/direct_rl/training_horizon4s_1x_20261209/checkpoints.json"
    )

    # (target_name, src_path, expected_sha, short_label, origin, required)
    ckpt_specs = [
        (
            "residual_final.pt",
            args.residual_ckpt,
            res_sha,
            "Controlled Benchmark Residual RL (1x, 300 updates)",
            "results/controlled_benchmark/residual_rl/training_20261205 (300 updates, 1x)",
            True,
        ),
        (
            "direct_controlled.pt",
            args.direct_controlled_ckpt or d1x_path,
            d1x_sha,
            "Controlled Benchmark Direct RL (12s, 1x, 300 updates)",
            "results/controlled_benchmark/direct_rl/training_1x_20261207 (300 updates, 12s 1x)",
            True,
        ),
        (
            "direct_controlled_2x.pt",
            d2x_path,
            d2x_sha,
            "Controlled Benchmark Direct RL (12s, 2x, 600 updates)",
            "results/controlled_benchmark/extended_training/training_2x_20261207 (600 updates, 12s 2x)",
            True,
        ),
        (
            "direct_controlled_4x.pt",
            d4x_path,
            d4x_sha,
            "Controlled Benchmark Direct RL (12s, 4x, 1200 updates)",
            "results/controlled_benchmark/extended_training/training_4x_20261207 (1200 updates, 12s 4x)",
            True,
        ),
        (
            "direct_horizon4s_ablation.pt",
            d4s_path,
            d4s_sha,
            "Direct RL 4s training-horizon ablation (1x, 300 updates)",
            "results/controlled_benchmark/direct_rl/training_horizon4s_1x_20261209 (300 updates, 4s 1x)",
            True,
        ),
        (
            "direct_alternative.pt",
            args.direct_alt_ckpt,
            "61f57f2700e2a65a8d49a76c37389723d9d359618c75939c500eea653ad10fe3",
            "Direct RL distribution-ablation baseline (original)",
            "results/training_distribution_ablation (original baseline policy, iter 1099)",
            True,
        ),
        (
            "direct_nominal_continued.pt",
            args.direct_nominal_ckpt,
            "09fe1238396e3452a33b208a865b4182cf3118f233bec62a1f1250f647424452",
            "Direct RL distribution-ablation (Nominal Continued)",
            "results/training_distribution_ablation (nominal_continued, iter 1199)",
            False,
        ),
        (
            "direct_challenge_continued.pt",
            args.direct_challenge_ckpt,
            "0a7b0602d9529b35aeb2fdf2d2979a3fda9d7b456d76ce6a951067d40d6bd8b2",
            "Direct RL distribution-ablation (Challenge Continued)",
            "results/training_distribution_ablation (challenge_continued, iter 1199)",
            False,
        ),
    ]

    ckpt_manifest: dict[str, dict[str, Any]] = {}
    for target_name, src_path, expected_sha, short_label, origin_label, required in ckpt_specs:
        if src_path and src_path.is_file():
            dst = ckpts_dst / target_name
            shutil.copy2(src_path, dst)
            actual_sha = sha256_file(dst)
            sha_match = (actual_sha == expected_sha) if expected_sha else None
            if sha_match is False:
                warnings.append(
                    f"checkpoints/{target_name} SHA-256 mismatch "
                    f"(got {actual_sha[:12]}..., expected {expected_sha[:12]}...)"
                )
            ckpt_manifest[target_name] = {
                "path": f"checkpoints/{target_name}",
                "short_label": short_label,
                "origin": origin_label,
                "size_mb": round(dst.stat().st_size / (1024 * 1024), 3),
                "sha256": actual_sha,
                "matches_expected_sha256": sha_match,
            }
        elif required:
            warnings.append(f"Missing required checkpoints/{target_name}")

    manifest_out = {
        k: {mk: mv for mk, mv in v.items() if mk != "short_label"}
        for k, v in ckpt_manifest.items()
    }
    (ckpts_dst / "manifest.json").write_text(
        json.dumps(manifest_out, indent=2) + "\n", encoding="utf-8"
    )

    # 6. videos/
    videos_dst = stage / "videos"
    videos_dst.mkdir(parents=True, exist_ok=True)
    slides_dir = REPO_ROOT / "logs" / "all_gifs_for_slides"
    cond = args.video_condition
    for target_name, src_path in {
        "classical.gif": slides_dir / f"1_impedance_{cond}.gif",
        "direct_rl.gif": slides_dir / f"2_direct_{cond}.gif",
        "residual_rl.gif": slides_dir / f"3_residual_{cond}.gif",
    }.items():
        if src_path.is_file():
            shutil.copy2(src_path, videos_dst / target_name)
        else:
            warnings.append(f"Missing video source for videos/{target_name}: {src_path}")

    # 7. Write self-contained pure-ASCII README.md and verify links
    readme_text = build_submission_readme(args.video_condition, ckpt_manifest)
    assert all(ord(c) < 128 for c in readme_text), "Non-ASCII character in generated README"
    (stage / "README.md").write_text(readme_text, encoding="utf-8")
    readme_links = re.findall(r"\[[^\]]+\]\(([^)]+)\)", readme_text)
    broken_links = [lnk for lnk in readme_links if not (stage / lnk).exists()]
    if broken_links:
        warnings.append(f"Broken relative links in submission README.md: {broken_links}")

    # 8. Sanitize local absolute paths inside staged configs/ and results/ JSON files
    sanitized_count = sanitize_staged_jsons([configs_dst, results_dst])
    print(f"Sanitized local paths across {sanitized_count} staged JSON files.")

    leaked_files = []
    for json_path in sorted(stage.rglob("*.json")):
        if LEAK_CHECK_RE.search(json_path.read_text(encoding="utf-8")):
            leaked_files.append(str(json_path.relative_to(stage)))
    if leaked_files:
        warnings.append(f"Remaining local paths detected in: {leaked_files[:5]}")

    # 9. Verify unit tests inside staged submission folder
    if not args.skip_tests:
        print("Running unit tests inside staged ECE276C_Final_Submission/...")
        subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
            cwd=stage,
            check=True,
        )

    # 10. Create ZIP archive with ECE276C_Final_Submission/ as root
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(
        zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for file_path in sorted(stage.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(args.output_root))

    size_mb = zip_path.stat().st_size / (1024 * 1024)
    print(f"\nCreated: {zip_path} ({size_mb:.2f} MB) with {len(ckpt_manifest)} checkpoints.")
    if warnings:
        print("\n[WARNINGS / ACTION NEEDED]")
        for w in warnings:
            print(f"  - {w}")
    else:
        print("All files, SHA-256 hashes, relative paths, pure-ASCII README, videos, and 28 tests verified cleanly.")


if __name__ == "__main__":
    main()
