"""Generate Fig 6: 6-regime benchmark comparison of v1.0 vs. Phase 2 adaptive controllers."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CONDITIONS = ["nominal", "hard", "extreme", "friction_shift", "mass_shift", "held_out"]
CONDITION_LABELS = [
    "Nominal\n(ID)",
    "Hard\n(ID)",
    "Extreme\n(High Mass)",
    "Friction Shift\n(Low mu)",
    "Mass Shift\n(OOD Mass)",
    "Held-Out\n(OOD Both)",
]
CONTROLLERS = [
    ("classical", "Classical PD (v1.0)", "#64748b"),
    ("residual_on", "Residual RL (v1.0)", "#dc2626"),
    ("integral_impedance", "Integral PID (Phase 2)", "#2563eb"),
    ("adaptive_payload", "Payload Observer (Phase 2)", "#059669"),
]
J4_BENCHMARK_LIMIT_NM = 43.5  # 50% of 87.0 Nm physical limit


def load_eval_dir(eval_dir: Path):
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    records = {}
    for row in summary:
        records[(row["condition"], row["controller"])] = {
            "episodes": row["episodes"],
            "successes": row["contact_verified_successes"],
            "success_rate": row["contact_verified_success_rate"] * 100.0,
            "j4_max_nm": row["effort_statistics"]["max"][3],
            "j4_rms_nm": row["effort_statistics"]["rms"][3],
            "steps": [],
            "returns": [],
        }

    for jf in sorted(eval_dir.glob("*.json")):
        if jf.name.endswith(".job.json") or jf.name in ("summary.json", "suite.json", "residual_ablation.json"):
            continue
        payload = json.loads(jf.read_text(encoding="utf-8"))
        if "episode_results" not in payload:
            continue
        job = payload["job"]
        key = (job["condition"], job["controller"])
        if key in records:
            records[key]["steps"].extend(ep["steps"] for ep in payload["episode_results"])
            records[key]["returns"].extend(ep["task_return"] for ep in payload["episode_results"])

    for val in records.values():
        val["mean_steps"] = float(np.mean(val["steps"])) if val["steps"] else float("nan")
        val["mean_return"] = float(np.mean(val["returns"])) if val["returns"] else float("nan")
    return records


def main():
    repo_root = Path(__file__).resolve().parents[1]
    eval_root = repo_root / "results" / "controlled_benchmark" / "evaluations"
    phase2_dir = eval_root / "phase2_full6_20261216"

    v1_dirs = [
        d for d in sorted(eval_root.iterdir())
        if d.is_dir() and not d.name.startswith("phase2_") and (d / "summary.json").exists()
    ]
    if not v1_dirs:
        raise FileNotFoundError(f"No v1.0 evaluation directory found under {eval_root}")

    merged = {}
    for d in v1_dirs:
        merged.update(load_eval_dir(d))
    merged.update(load_eval_dir(phase2_dir))

    print("=== Complete 6-Regime Benchmark Comparison (v1.0 vs. Phase 2) ===")
    header = f"{'Condition':<15} | {'Controller':<20} | {'Success':<14} | {'Mean Steps':>10} | {'J4 Max (Nm)':>11}"
    print(header)
    print("-" * len(header))
    for cond in CONDITIONS:
        for ctrl, _, _ in CONTROLLERS:
            r = merged.get((cond, ctrl))
            if r is None:
                continue
            succ_str = f"{r['successes']}/{r['episodes']} ({r['success_rate']:.1f}%)"
            print(f"{cond:<15} | {ctrl:<20} | {succ_str:<14} | {r['mean_steps']:>10.1f} | {r['j4_max_nm']:>11.2f}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=300)
    x = np.arange(len(CONDITIONS))
    width = 0.19

    for idx, (ctrl, label, color) in enumerate(CONTROLLERS):
        offset = (idx - 1.5) * width
        rates = [merged[(c, ctrl)]["success_rate"] for c in CONDITIONS]
        j4_max = [merged[(c, ctrl)]["j4_max_nm"] for c in CONDITIONS]

        bars1 = ax1.bar(x + offset, rates, width, label=label, color=color, edgecolor="white", linewidth=0.6)
        ax2.bar(x + offset, j4_max, width, label=label, color=color, edgecolor="white", linewidth=0.6)

        if ctrl in ("classical", "adaptive_payload"):
            for bar, val in zip(bars1, rates):
                if val in (0.0, 100.0) and bar.get_x() > 3.2:
                    ax1.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + 1.8,
                        f"{val:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        fontweight="bold",
                        color=color,
                    )

    ax1.axvspan(3.5, 5.5, color="#fef3c7", alpha=0.45, zorder=0, label="OOD Heavy Payload (1.7-2.1 kg)")
    ax2.axvspan(3.5, 5.5, color="#fef3c7", alpha=0.45, zorder=0)
    ax2.axhline(J4_BENCHMARK_LIMIT_NM, color="#b91c1c", linestyle="--", linewidth=1.3, label="50% Benchmark Limit (43.5 Nm)")

    ax1.set_title("A. Contact-Verified Grasp Success Rate Across 6 Regimes", fontsize=11.5, fontweight="bold", pad=10)
    ax1.set_ylabel("Success Rate (% over 96 episodes / regime)", fontsize=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(CONDITION_LABELS, fontsize=8.8)
    ax1.set_ylim(0, 112)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=8.2, framealpha=0.92)

    ax2.set_title("B. Peak Elbow (J4) Torque vs. 50% Actuation Ceiling", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylabel("Peak J4 Applied Torque (Nm)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(CONDITION_LABELS, fontsize=8.8)
    ax2.set_ylim(0, 48.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.2, framealpha=0.92)

    fig.suptitle(
        "Phase 2 Adaptive Payload Compensation Achieves 96/96 Across All 6 Regimes Within 50% Effort Limits",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_dir = repo_root / "results" / "figures" / "controlled_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig6_phase2_adaptation_comparison.png"
    pdf_path = out_dir / "fig6_phase2_adaptation_comparison.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    print(f"\nSaved updated Fig 6 to:\n  - {png_path}\n  - {pdf_path}")


if __name__ == "__main__":
    main()
