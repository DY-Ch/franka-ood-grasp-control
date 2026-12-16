"""Generate Fig 7: 6-regime ablation comparison across v1.0, Phase 2, and Phase 3 Residual RL."""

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
J4_BENCHMARK_LIMIT_NM = 43.5  # 50% of 87.0 Nm physical limit


def load_controller_metrics(eval_dir: Path, controller: str) -> dict:
    summary = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
    records = {}
    for row in summary:
        if row["controller"] != controller:
            continue
        records[row["condition"]] = {
            "episodes": row["episodes"],
            "successes": row["contact_verified_successes"],
            "success_rate": row["contact_verified_success_rate"] * 100.0,
            "j4_max_nm": row["effort_statistics"]["max"][3],
            "j4_rms_nm": row["effort_statistics"]["rms"][3],
            "steps": [],
            "res_samples": 0,
            "res_sq_sum": np.zeros(8, dtype=np.float64),
        }

    for jf in sorted(eval_dir.glob("*.json")):
        if jf.name.endswith(".job.json") or jf.name in ("summary.json", "suite.json", "residual_ablation.json"):
            continue
        payload = json.loads(jf.read_text(encoding="utf-8"))
        if "episode_results" not in payload:
            continue
        job = payload["job"]
        if job["controller"] != controller or job["condition"] not in records:
            continue
        rec = records[job["condition"]]
        rec["steps"].extend(ep["steps"] for ep in payload["episode_results"])
        res = payload.get("residual_statistics")
        if res:
            n = int(res["samples"])
            rms = np.asarray(res["rms"], dtype=np.float64)
            rec["res_samples"] += n
            rec["res_sq_sum"] += n * np.square(rms)

    for rec in records.values():
        rec["mean_steps"] = float(np.mean(rec["steps"])) if rec["steps"] else float("nan")
        if rec["res_samples"] > 0:
            pooled = np.sqrt(rec["res_sq_sum"] / rec["res_samples"])
            rec["arm_res_rms"] = float(np.mean(pooled[:7]))
            rec["grip_res_rms"] = float(pooled[7])
        else:
            rec["arm_res_rms"] = 0.0
            rec["grip_res_rms"] = 0.0
    return records


def main():
    repo_root = Path(__file__).resolve().parents[1]
    eval_root = repo_root / "results" / "controlled_benchmark" / "evaluations"

    v1_dirs = [
        d for d in sorted(eval_root.iterdir())
        if d.is_dir() and not d.name.startswith(("phase2_", "phase3_")) and (d / "summary.json").exists()
    ]
    if not v1_dirs:
        raise FileNotFoundError(f"No v1.0 evaluation directory found under {eval_root}")

    v1_res = {}
    for d in v1_dirs:
        v1_res.update(load_controller_metrics(d, "residual_on"))

    variants = [
        ("v1_residual", "v1.0 Residual RL", "#dc2626", v1_res),
        (
            "phase2_adaptive",
            "Phase 2 Adaptive Base",
            "#64748b",
            load_controller_metrics(eval_root / "phase2_full6_20261216", "adaptive_payload"),
        ),
        (
            "ablation_base",
            "P3 Ablation: Base Only",
            "#f59e0b",
            load_controller_metrics(eval_root / "phase3_ablation_base_only_20261217", "residual_on"),
        ),
        (
            "ablation_hist",
            "P3 Ablation: +History (No Gate)",
            "#2563eb",
            load_controller_metrics(eval_root / "phase3_ablation_hist_nogate_20261217", "residual_on"),
        ),
        (
            "phase3_full",
            "Phase 3 Full (+History +Gate)",
            "#059669",
            load_controller_metrics(eval_root / "phase3_full6_20261217", "residual_on"),
        ),
    ]

    print("=== Complete 6-Regime Ablation Comparison (v1.0 vs. Phase 2 vs. Phase 3) ===")
    header = (
        f"{'Condition':<15} | {'Variant':<31} | {'Success':<14} | "
        f"{'Steps':>6} | {'J4 Max':>6} | {'J4 RMS':>6} | {'Arm RMS':>7} | {'Grip RMS':>8}"
    )
    print(header)
    print("-" * len(header))
    for cond in CONDITIONS:
        for _, label, _, data in variants:
            r = data[cond]
            succ_str = f"{r['successes']}/{r['episodes']} ({r['success_rate']:.1f}%)"
            print(
                f"{cond:<15} | {label:<31} | {succ_str:<14} | "
                f"{r['mean_steps']:>6.1f} | {r['j4_max_nm']:>6.2f} | {r['j4_rms_nm']:>6.2f} | "
                f"{r['arm_res_rms']:>7.4f} | {r['grip_res_rms']:>8.4f}"
            )
        print("-" * len(header))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.6), dpi=300)
    x = np.arange(len(CONDITIONS))
    width = 0.16

    for idx, (key, label, color, data) in enumerate(variants):
        offset = (idx - 2.0) * width
        rates = [data[c]["success_rate"] for c in CONDITIONS]
        j4_max = [data[c]["j4_max_nm"] for c in CONDITIONS]

        bars1 = ax1.bar(x + offset, rates, width, label=label, color=color, edgecolor="white", linewidth=0.5)
        ax2.bar(x + offset, j4_max, width, label=label, color=color, edgecolor="white", linewidth=0.5)

        if key in ("v1_residual", "phase3_full"):
            for bar, val in zip(bars1, rates):
                if bar.get_x() > 1.7:
                    ax1.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        val + 1.5,
                        f"{val:.0f}%",
                        ha="center",
                        va="bottom",
                        fontsize=7.2,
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
    ax1.set_ylim(0, 113)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower left", fontsize=7.8, framealpha=0.92)

    ax2.set_title("B. Peak Elbow (J4) Torque vs. 50% Actuation Ceiling", fontsize=11.5, fontweight="bold", pad=10)
    ax2.set_ylabel("Peak J4 Applied Torque (Nm)", fontsize=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(CONDITION_LABELS, fontsize=8.8)
    ax2.set_ylim(0, 48.0)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.92)

    fig.suptitle(
        "Phase 3 Ablation: Adaptive Base, Proprioceptive History & Directional Safety Gate Across 6 Regimes",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_dir = repo_root / "results" / "figures" / "controlled_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig7_phase3_ablation_comparison.png"
    pdf_path = out_dir / "fig7_phase3_ablation_comparison.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    print(f"\nSaved Fig 7 to:\n  - {png_path}\n  - {pdf_path}")


if __name__ == "__main__":
    main()
