"""Generate publication-quality IEEE figures for the Controlled Benchmark report."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "results" / "controlled_benchmark"

SUMMARY_12S_CSV = BENCH_DIR / "summary_all_methods_20261207" / "summary.csv"
ABLATION_JSON = BENCH_DIR / "summary_all_methods_20261207" / "residual_ablation.json"
SUMMARY_4S_CSV = (
    BENCH_DIR / "evaluations" / "direct_horizon4s_1x_20261209" / "summary.csv"
)

DIRECT_12S_TRAINING_CSVS = [
    BENCH_DIR / "direct_rl" / "training_1x_20261207" / "training.csv",
    BENCH_DIR / "extended_training" / "training_2x_20261207" / "training.csv",
    BENCH_DIR / "extended_training" / "training_4x_20261207" / "training.csv",
]
DIRECT_4S_TRAINING_CSV = (
    BENCH_DIR / "direct_rl" / "training_horizon4s_1x_20261209" / "training.csv"
)
RESIDUAL_1X_TRAINING_CSV = (
    BENCH_DIR / "residual_rl" / "training_20261205" / "training.csv"
)

# Order conditions from In-Distribution -> OOD
CONDITION_ORDER = [
    "nominal",
    "hard",
    "extreme",
    "friction_shift",
    "mass_shift",
    "held_out",
]
CONDITION_LABELS = {
    "nominal": "Nominal\n(ID)",
    "hard": "Hard\n(ID)",
    "extreme": "Extreme\n(ID)",
    "friction_shift": "Friction Shift\n(OOD μ)",
    "mass_shift": "Mass Shift\n(OOD m)",
    "held_out": "Held-Out\n(OOD m+μ)",
}

# Colorblind-safe Okabe-Ito inspired palette
COLORS = {
    "classical": "#0072B2",  # Deep blue
    "residual_off": "#56B4E9",  # Sky blue
    "residual_on": "#E69F00",  # Amber / orange
    "direct_12s_1x": "#009E73",  # Teal green
    "direct_12s_2x": "#CC79A7",  # Muted magenta
    "direct_12s_4x": "#D55E00",  # Vermilion red
    "direct_4s_1x": "#6A3D9A",  # Purple
    "direct_all": "#7F7F7F",  # Neutral gray
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
            "mathtext.fontset": "stix",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.8,
            "ytick.labelsize": 7.8,
            "legend.fontsize": 7.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing expected CSV file: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) < 2:
        return values.copy()
    out = np.empty_like(values, dtype=float)
    half = window // 2
    for i in range(len(values)):
        lo = max(0, i - half)
        hi = min(len(values), i + half + 1)
        out[i] = float(np.mean(values[lo:hi]))
    return out


def wilson_ci(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z / denom) * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)
    return max(0.0, center - margin), min(1.0, center + margin)


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, dpi: int) -> None:
    png_path = out_dir / f"{stem}.png"
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(pdf_path)
    plt.close(fig)
    print(f"Saved: {png_path.name} and {pdf_path.name}")


def index_summary_records(
    rows_12s: list[dict[str, str]], rows_4s: list[dict[str, str]]
) -> dict[tuple[str, str], dict[str, str]]:
    """Index rows by (condition, variant_key)."""
    indexed: dict[tuple[str, str], dict[str, str]] = {}
    transition_map = {
        "2457600": "direct_12s_1x",
        "4915200": "direct_12s_2x",
        "9830400": "direct_12s_4x",
    }
    for row in rows_12s:
        cond = row["condition"]
        ctrl = row["controller"]
        if ctrl == "direct_rl":
            trans = str(row.get("training_transitions", "")).strip()
            key = transition_map.get(trans, f"direct_12s_{trans}")
        else:
            key = ctrl
        indexed[(cond, key)] = row

    for row in rows_4s:
        indexed[(row["condition"], "direct_4s_1x")] = row

    return indexed


def load_training_series(paths: list[Path]) -> dict[str, np.ndarray]:
    """Load and concatenate sequential training.csv segments, sorted by update."""
    by_update: dict[int, dict[str, str]] = {}
    for path in paths:
        for row in load_csv_rows(path):
            upd = int(row["completed_updates"])
            by_update[upd] = row
    ordered = [by_update[k] for k in sorted(by_update)]
    return {
        "updates": np.array(
            [int(r["completed_updates"]) for r in ordered], dtype=float
        ),
        "transitions_m": np.array(
            [float(r["cumulative_transitions"]) / 1e6 for r in ordered], dtype=float
        ),
        "task_reward": np.array(
            [float(r["task_reward"]) for r in ordered], dtype=float
        ),
        "value_loss": np.array([float(r["value_loss"]) for r in ordered], dtype=float),
        "action_std": np.array([float(r["action_std"]) for r in ordered], dtype=float),
        "entropy_loss": np.array(
            [float(r["entropy_loss"]) for r in ordered], dtype=float
        ),
    }


def plot_fig1_success_rates(
    indexed: dict[tuple[str, str], dict[str, str]], out_dir: Path, dpi: int
) -> None:
    fig, ax = plt.subplots(figsize=(7.16, 3.05))
    x = np.arange(len(CONDITION_ORDER))
    width = 0.19

    series_spec = [
        ("classical", "Classical Impedance (35 N)", COLORS["classical"]),
        ("residual_off", "Residual OFF (Same Ckpt)", COLORS["residual_off"]),
        ("residual_on", "Residual ON (1x, 2.46M)", COLORS["residual_on"]),
        (
            "direct_12s_1x",
            "Direct RL (12s 1x/2x/4x & 4s 1x: all 0/96)",
            COLORS["direct_all"],
        ),
    ]

    offsets = np.linspace(-1.5 * width, 1.5 * width, len(series_spec))
    for offset, (key, label, color) in zip(offsets, series_spec, strict=True):
        rates = []
        yerr_low = []
        yerr_high = []
        counts = []
        for cond in CONDITION_ORDER:
            row = indexed[(cond, key)]
            succ = int(row["contact_verified_successes"])
            ep = int(row["episodes"])
            rate = 100.0 * succ / ep
            lo, hi = wilson_ci(succ, ep)
            rates.append(rate)
            counts.append((succ, ep))
            if succ > 0:
                yerr_low.append(max(0.0, rate - 100.0 * lo))
                yerr_high.append(max(0.0, 100.0 * hi - rate))
            else:
                yerr_low.append(0.0)
                yerr_high.append(0.0)

        bars = ax.bar(
            x + offset,
            rates,
            width=width * 0.92,
            label=label,
            color=color,
            edgecolor="#222222",
            linewidth=0.55,
            zorder=3,
        )
        ax.errorbar(
            x + offset,
            rates,
            yerr=[yerr_low, yerr_high],
            fmt="none",
            ecolor="#222222",
            elinewidth=0.85,
            capsize=2.0,
            zorder=4,
        )

        for bar, (succ, ep), hi_err in zip(bars, counts, yerr_high, strict=True):
            bx = bar.get_x() + bar.get_width() / 2.0
            by = bar.get_height()
            if succ == 0:
                ax.text(
                    bx,
                    2.0,
                    "0%",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color="#555555",
                    rotation=90,
                )
            else:
                ax.text(
                    bx,
                    by + hi_err + 1.8,
                    f"{succ}/{ep}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    color="#111111",
                    rotation=0 if succ == ep else 0,
                )

    # Visual divider between In-Distribution and OOD conditions
    ax.axvline(2.5, color="#444444", linestyle=":", linewidth=1.0, zorder=2)
    ax.text(
        1.0,
        112.5,
        "In-Distribution (Trained on 0.7–1.5 kg, μ ∈ [0.06, 0.22])",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#333333",
    )
    ax.text(
        4.0,
        112.5,
        "Out-of-Distribution (OOD)",
        ha="center",
        va="center",
        fontsize=7.8,
        fontweight="bold",
        color="#333333",
    )

    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER])
    ax.set_ylabel("Contact-Verified Success Rate (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_axisbelow(True)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        ncol=2,
        frameon=False,
        columnspacing=1.4,
    )
    ax.set_title(
        "Controlled Benchmark Success Rates Across Conditions (35 N / 50% Torque Limits, n = 96 Episodes/Condition)"
    )

    fig.tight_layout()
    save_figure(fig, out_dir, "fig1_success_rate_comparison", dpi)


def plot_fig2_training_dynamics(out_dir: Path, dpi: int, smooth_window: int) -> None:
    d12 = load_training_series(DIRECT_12S_TRAINING_CSVS)
    d4 = load_training_series([DIRECT_4S_TRAINING_CSV])
    has_residual = RESIDUAL_1X_TRAINING_CSV.is_file()
    res = load_training_series([RESIDUAL_1X_TRAINING_CSV]) if has_residual else None

    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.55), sharex=True)
    milestones = [(2.4576, "1x"), (4.9152, "2x"), (9.8304, "4x")]

    panels = [
        ("task_reward", "Mean Task Reward", "(a) Benchmark Task Reward", False),
        ("value_loss", "Mean Value Loss (log scale)", "(b) Critic Value Loss", True),
        ("action_std", "Mean Policy Action Std", "(c) Policy Action Std", False),
    ]

    for ax, (field, ylabel, title, use_log) in zip(axes, panels, strict=True):
        # Raw faint curves + smoothed bold curves
        ax.plot(
            d12["transitions_m"],
            d12[field],
            color=COLORS["direct_12s_4x"],
            alpha=0.18,
            linewidth=0.7,
        )
        ax.plot(
            d12["transitions_m"],
            moving_average(d12[field], smooth_window),
            color=COLORS["direct_12s_4x"],
            linewidth=1.55,
            label="Direct RL 12s (1x→2x→4x)",
        )

        ax.plot(
            d4["transitions_m"],
            d4[field],
            color=COLORS["direct_4s_1x"],
            alpha=0.22,
            linewidth=0.7,
        )
        ax.plot(
            d4["transitions_m"],
            moving_average(d4[field], smooth_window),
            color=COLORS["direct_4s_1x"],
            linewidth=1.65,
            linestyle="-",
            label="Direct RL 4s Ablation (1x)",
        )

        if res is not None:
            ax.plot(
                res["transitions_m"],
                res[field],
                color=COLORS["residual_on"],
                alpha=0.20,
                linewidth=0.7,
            )
            ax.plot(
                res["transitions_m"],
                moving_average(res[field], smooth_window),
                color=COLORS["residual_on"],
                linewidth=1.45,
                linestyle="--",
                label="Residual RL 12s (1x)",
            )

        for m_val, m_lbl in milestones:
            ax.axvline(m_val, color="#666666", linestyle=":", linewidth=0.75, alpha=0.8)
            if use_log:
                y_top = ax.get_ylim()[1]
            else:
                y_top = ax.get_ylim()[1]
            ax.text(
                m_val,
                0.97,
                m_lbl,
                transform=ax.get_xaxis_transform(),
                ha="right",
                va="top",
                fontsize=6.8,
                color="#555555",
                bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.7),
            )

        if use_log:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("Transitions (×10⁶)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 10.1)
        ax.set_xticks([0, 2.5, 5.0, 7.5, 10.0])

    # Annotate key endpoints on panel (a)
    axes[0].annotate(
        "4s 1x: 0.237\n(≈ 12s 2x in 0.5× steps)",
        xy=(d4["transitions_m"][-1], d4["task_reward"][-1]),
        xytext=(3.2, 0.285),
        fontsize=6.5,
        color=COLORS["direct_4s_1x"],
        arrowprops=dict(arrowstyle="->", color=COLORS["direct_4s_1x"], lw=0.8),
    )
    axes[0].annotate(
        "4x collapse\n(0.100)",
        xy=(d12["transitions_m"][-1], d12["task_reward"][-1]),
        xytext=(6.6, 0.03),
        fontsize=6.5,
        color=COLORS["direct_12s_4x"],
        arrowprops=dict(arrowstyle="->", color=COLORS["direct_12s_4x"], lw=0.8),
    )

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.07),
        ncol=3 if has_residual else 2,
        frameon=False,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    save_figure(fig, out_dir, "fig2_training_dynamics", dpi)


def plot_fig3_behavioral_diagnostics(
    indexed: dict[tuple[str, str], dict[str, str]], out_dir: Path, dpi: int
) -> None:
    fig, axes = plt.subplots(3, 1, figsize=(7.16, 6.45), sharex=True)
    x = np.arange(len(CONDITION_ORDER))

    # Panel (a): Driven finger effort (Classical vs all 4 Direct RL variants)
    ax = axes[0]
    specs_a = [
        ("classical", "Classical (35 N)", COLORS["classical"]),
        ("direct_12s_1x", "Direct RL 12s (1x)", COLORS["direct_12s_1x"]),
        ("direct_12s_2x", "Direct RL 12s (2x)", COLORS["direct_12s_2x"]),
        ("direct_12s_4x", "Direct RL 12s (4x)", COLORS["direct_12s_4x"]),
        ("direct_4s_1x", "Direct RL 4s (1x)", COLORS["direct_4s_1x"]),
    ]
    w5 = 0.155
    offs5 = np.linspace(-2 * w5, 2 * w5, len(specs_a))
    for off, (key, label, color) in zip(offs5, specs_a, strict=True):
        vals = [
            float(indexed[(c, key)]["driven_finger_n_mean"]) for c in CONDITION_ORDER
        ]
        ax.bar(
            x + off,
            vals,
            width=w5 * 0.9,
            label=label,
            color=color,
            edgecolor="#222222",
            linewidth=0.45,
            zorder=3,
        )
    ax.axhline(0.0, color="#111111", linewidth=0.9, zorder=4)
    ax.text(
        5.42,
        1.2,
        "Opening (+)",
        ha="right",
        va="bottom",
        fontsize=7.0,
        color="#444444",
        fontstyle="italic",
    )
    ax.text(
        5.42,
        -1.4,
        "Closing (−)",
        ha="right",
        va="top",
        fontsize=7.0,
        color="#444444",
        fontstyle="italic",
    )
    ax.set_ylabel("Mean Finger Effort (N)")
    ax.set_ylim(-18.0, 14.0)
    ax.set_title(
        "(a) Gripper Effort Direction: All Direct RL Policies Remain Open (+), Failing to Close & Lift"
    )
    ax.axvline(2.5, color="#444444", linestyle=":", linewidth=0.9)

    # Panel (b): Direct RL left-finger mean contact force (highlights 4s & 2x contact vs 4x 0N collapse)
    ax = axes[1]
    specs_b = specs_a[1:]
    w4 = 0.18
    offs4 = np.linspace(-1.5 * w4, 1.5 * w4, len(specs_b))
    for off, (key, label, color) in zip(offs4, specs_b, strict=True):
        vals = [
            float(indexed[(c, key)]["left_cube_normal_n_mean"]) for c in CONDITION_ORDER
        ]
        bars = ax.bar(
            x + off,
            vals,
            width=w4 * 0.9,
            color=color,
            edgecolor="#222222",
            linewidth=0.45,
            zorder=3,
        )
        if key == "direct_12s_4x":
            for bar in bars:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    0.025,
                    "0",
                    ha="center",
                    va="bottom",
                    fontsize=6.5,
                    color=COLORS["direct_12s_4x"],
                    fontweight="bold",
                )
    ax.set_ylabel("Left Contact Force (N)")
    ax.set_ylim(0, 1.32)
    ax.set_title(
        "(b) Direct RL Mean Finger–Cube Contact Force: 4s Improves Contact; 12s 4x Collapses to 0.0 N"
    )
    ax.axvline(2.5, color="#444444", linestyle=":", linewidth=0.9)

    # Panel (c): Arm Joint 2 Mean Absolute Torque (exposes 4x saturation near 43.5 Nm limit)
    ax = axes[2]
    for off, (key, label, color) in zip(offs5, specs_a, strict=True):
        vals = [
            float(indexed[(c, key)]["arm_joint2_nm_mean_abs"]) for c in CONDITION_ORDER
        ]
        ax.bar(
            x + off,
            vals,
            width=w5 * 0.9,
            color=color,
            edgecolor="#222222",
            linewidth=0.45,
            zorder=3,
        )
    ax.axhline(
        43.5,
        color="#B22222",
        linestyle="--",
        linewidth=1.0,
        zorder=4,
    )
    ax.text(
        0.02,
        44.4,
        "50% Actuator Torque Limit (43.5 Nm)",
        ha="left",
        va="bottom",
        fontsize=7.0,
        color="#B22222",
        fontweight="bold",
    )
    ax.set_ylabel("Joint 2 |τ| Mean (Nm)")
    ax.set_ylim(0, 50.0)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER])
    ax.set_title(
        "(c) Arm Joint 2 Mean Absolute Torque: 12s 4x Policy Saturates Near the 43.5 Nm Ceiling (~40.5 Nm)"
    )
    ax.axvline(2.5, color="#444444", linestyle=":", linewidth=0.9)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.015),
        ncol=5,
        frameon=False,
        columnspacing=0.9,
        handletextpad=0.4,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save_figure(fig, out_dir, "fig3_behavioral_diagnostics", dpi)


def plot_fig4_residual_paired_ablation(out_dir: Path, dpi: int) -> None:
    if not ABLATION_JSON.is_file():
        print(f"Skipping Fig 4 (not found): {ABLATION_JSON}")
        return

    raw = json.loads(ABLATION_JSON.read_text(encoding="utf-8"))
    by_cond = {entry["condition"]: entry for entry in raw}

    fig, ax = plt.subplots(figsize=(7.16, 2.75))
    x = np.arange(len(CONDITION_ORDER))

    both = np.array([by_cond[c]["both_success"] for c in CONDITION_ORDER], dtype=float)
    on_only = np.array([by_cond[c]["on_only"] for c in CONDITION_ORDER], dtype=float)
    off_only = np.array([by_cond[c]["off_only"] for c in CONDITION_ORDER], dtype=float)
    neither = np.array(
        [by_cond[c]["neither_success"] for c in CONDITION_ORDER], dtype=float
    )
    totals = np.array([by_cond[c]["episodes"] for c in CONDITION_ORDER], dtype=float)

    p_both = 100.0 * both / totals
    p_on = 100.0 * on_only / totals
    p_off = 100.0 * off_only / totals
    p_neither = 100.0 * neither / totals

    w = 0.56
    ax.bar(
        x,
        p_both,
        width=w,
        label="Both ON & OFF Succeed",
        color="#009E73",
        edgecolor="#222222",
        linewidth=0.5,
    )
    ax.bar(
        x,
        p_on,
        width=w,
        bottom=p_both,
        label="ON Only (Residual Helped)",
        color="#56B4E9",
        edgecolor="#222222",
        linewidth=0.5,
    )
    ax.bar(
        x,
        p_off,
        width=w,
        bottom=p_both + p_on,
        label="OFF Only (Residual Hurt)",
        color="#D55E00",
        edgecolor="#222222",
        linewidth=0.5,
    )
    ax.bar(
        x,
        p_neither,
        width=w,
        bottom=p_both + p_on + p_off,
        label="Neither Succeeds",
        color="#CCCCCC",
        edgecolor="#222222",
        linewidth=0.5,
    )

    # Label non-zero segments with exact episode counts
    segments = [
        (p_both, both, np.zeros_like(p_both), "#FFFFFF"),
        (p_on, on_only, p_both, "#111111"),
        (p_off, off_only, p_both + p_on, "#FFFFFF"),
        (p_neither, neither, p_both + p_on + p_off, "#222222"),
    ]
    for heights, counts, bottoms, txt_color in segments:
        for xi, h, cnt, b in zip(x, heights, counts, bottoms, strict=True):
            if cnt > 0 and h >= 7.0:
                ax.text(
                    xi,
                    b + h / 2.0,
                    f"{int(cnt)}",
                    ha="center",
                    va="center",
                    fontsize=7.3,
                    fontweight="bold",
                    color=txt_color,
                )

    ax.axvline(2.5, color="#444444", linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([CONDITION_LABELS[c] for c in CONDITION_ORDER])
    ax.set_ylabel("Paired Episodes (%)")
    ax.set_ylim(0, 105)
    ax.set_title(
        "Experiment C: Same-Checkpoint Paired Residual ON vs. OFF Breakdown (Counts out of 96 Episodes)"
    )
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=4,
        frameon=False,
        columnspacing=1.1,
    )

    fig.tight_layout()
    save_figure(fig, out_dir, "fig4_residual_paired_ablation", dpi)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "figures" / "controlled_benchmark",
    )
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--smooth-window",
        type=int,
        default=15,
        help="Centered moving-average window (in PPO updates) for training curves.",
    )
    args = parser.parse_args()

    configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows_12s = load_csv_rows(SUMMARY_12S_CSV)
    rows_4s = load_csv_rows(SUMMARY_4S_CSV)
    indexed = index_summary_records(rows_12s, rows_4s)

    plot_fig1_success_rates(indexed, args.output_dir, args.dpi)
    plot_fig2_training_dynamics(args.output_dir, args.dpi, args.smooth_window)
    plot_fig3_behavioral_diagnostics(indexed, args.output_dir, args.dpi)
    plot_fig4_residual_paired_ablation(args.output_dir, args.dpi)

    print(f"\nAll figures generated in: {args.output_dir}")


if __name__ == "__main__":
    main()
