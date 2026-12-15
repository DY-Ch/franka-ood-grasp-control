"""Generate Fig 5: OOD failure boundary and linear impedance sag analysis."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
G = 9.81

SKIP_FILENAMES = {
    "summary.json",
    "suite.json",
    "checkpoints.json",
    "run_config.json",
    "progress.json",
    "config.json",
    "residual_ablation.json",
}

REGIME_BOXES: dict[str, tuple[float, float, float, float, str, tuple[float, float]]] = {
    # condition: (m_min, m_max, f_min, f_max, display_label, (label_x, label_y))
    "friction_shift": (0.70, 1.50, 0.025, 0.045, "Friction shift", (0.70, 0.021)),
    "extreme": (0.80, 1.60, 0.050, 0.180, "Extreme", (0.815, 0.175)),
    "mass_shift": (1.70, 2.10, 0.060, 0.220, "Mass shift", (1.715, 0.215)),
    "held_out": (1.70, 2.10, 0.025, 0.045, "Held-out", (1.70, 0.021)),
}


def infer_tag(
    data: dict[str, Any],
    path: Path,
    field_names: tuple[str, ...],
    candidates: tuple[str, ...],
) -> str:
    for container in (data, data.get("job"), data.get("controlled_benchmark")):
        if isinstance(container, dict):
            for field in field_names:
                val = container.get(field)
                if isinstance(val, str) and val.strip():
                    return val.strip().lower()
    path_str = str(path).lower()
    for cand in candidates:
        if cand in path_str:
            return cand
    return "unknown"


def load_episodes(
    eval_root: Path,
    suites: tuple[str, ...],
    conditions: tuple[str, ...],
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    target_suites = {s.lower() for s in suites}
    target_conds = {c.lower() for c in conditions}
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)

    for path in sorted(eval_root.rglob("*.json")):
        name_l = path.name.lower()
        if name_l in SKIP_FILENAMES or name_l.endswith(".job.json") or name_l.endswith(".batch.json"):
            continue
        rel = path.relative_to(eval_root)
        suite = rel.parts[0] if len(rel.parts) > 1 else "."
        if target_suites and suite.lower() not in target_suites:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        episodes = data.get("episode_results")
        if not isinstance(episodes, list) or not episodes:
            continue

        cond = infer_tag(
            data,
            path,
            ("condition", "condition_name", "tier"),
            ("mass_shift", "held_out", "friction_shift", "extreme", "hard", "nominal"),
        )
        if cond not in target_conds:
            continue

        ctrl = infer_tag(
            data,
            path,
            ("controller", "controller_name", "method"),
            ("residual_off", "residual_on", "classical", "direct_rl"),
        )
        if ctrl in {"classical", "residual_off", "residual_on"}:
            grouped[(cond, ctrl)].extend(episodes)

    return grouped


def compute_empirical_cutoff(episodes: list[dict[str, Any]]) -> tuple[float, float, float, int]:
    pass_masses = [float(e["mass_kg"]) for e in episodes if bool(e["contact_verified_success"])]
    fail_masses = [float(e["mass_kg"]) for e in episodes if not bool(e["contact_verified_success"])]
    max_pass = max(pass_masses)
    min_fail = min(fail_masses)
    overlap = sum(min_fail <= m <= max_pass for m in pass_masses + fail_masses) if min_fail <= max_pass else 0
    midpoint = 0.5 * (max_pass + min_fail)
    return max_pass, min_fail, midpoint, overlap


def fit_linear(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float, float]:
    slope, intercept = np.polyfit(xs, ys, 1)
    r = float(np.corrcoef(xs, ys)[0, 1])
    return float(slope), float(intercept), r


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.2,
            "axes.linewidth": 0.85,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=REPO_ROOT / "results" / "controlled_benchmark" / "evaluations",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "figures" / "controlled_benchmark",
    )
    parser.add_argument("--stem", type=str, default="fig5_ood_failure_analysis")
    parser.add_argument("--kz", type=float, default=300.0, help="Cartesian vertical stiffness (N/m).")
    parser.add_argument("--z-lift", type=float, default=0.155, help="Commanded lift height (m).")
    parser.add_argument("--z-req", type=float, default=0.100, help="Required lift clearance threshold (m).")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    conditions = ("extreme", "friction_shift", "mass_shift", "held_out")
    grouped = load_episodes(
        args.eval_root,
        suites=("classical_20261205", "residual_20261205"),
        conditions=conditions,
    )

    missing = [
        (c, ctrl)
        for c in conditions
        for ctrl in ("classical", "residual_on")
        if not grouped.get((c, ctrl))
    ]
    if missing:
        raise RuntimeError(f"Missing evaluation records for: {missing}")

    # Compute physical and empirical critical mass boundaries
    delta_z_max = args.z_lift - args.z_req
    m_theory = (args.kz * delta_z_max) / G

    all_cls = [e for c in conditions for e in grouped[(c, "classical")]]
    all_res = [e for c in conditions for e in grouped[(c, "residual_on")]]

    cls_max_p, cls_min_f, m_cls, cls_ov = compute_empirical_cutoff(all_cls)
    res_max_p, res_min_f, m_res, res_ov = compute_empirical_cutoff(all_res)

    # Pair classical & residual_on episodes by (condition, seed, environment, episode)
    paired_points: dict[str, list[tuple[float, float]]] = {
        "both_pass": [],
        "cls_only": [],
        "both_fail": [],
    }
    for cond in conditions:
        cls_map = {
            (int(e["seed"]), int(e["environment"]), int(e["episode"])): e
            for e in grouped[(cond, "classical")]
        }
        res_map = {
            (int(e["seed"]), int(e["environment"]), int(e["episode"])): e
            for e in grouped[(cond, "residual_on")]
        }
        common_keys = sorted(set(cls_map) & set(res_map))
        if len(common_keys) != len(cls_map):
            raise RuntimeError(f"Paired key mismatch in {cond}: {len(common_keys)} vs {len(cls_map)}")
        for k in common_keys:
            ec, er = cls_map[k], res_map[k]
            m, mu = float(ec["mass_kg"]), float(ec["friction"])
            sc, sr = bool(ec["contact_verified_success"]), bool(er["contact_verified_success"])
            if sc and sr:
                paired_points["both_pass"].append((m, mu))
            elif sc and not sr:
                paired_points["cls_only"].append((m, mu))
            else:
                paired_points["both_fail"].append((m, mu))

    # Extract OOD (mass_shift + held_out) return arrays for Panel (b)
    ood_data: dict[tuple[str, str], tuple[np.ndarray, np.ndarray]] = {}
    for cond in ("mass_shift", "held_out"):
        for ctrl in ("classical", "residual_on"):
            eps = grouped[(cond, ctrl)]
            ood_data[(cond, ctrl)] = (
                np.array([float(e["mass_kg"]) for e in eps], dtype=float),
                np.array([float(e["task_return"]) for e in eps], dtype=float),
            )

    cls_ood_m = np.concatenate([ood_data[("mass_shift", "classical")][0], ood_data[("held_out", "classical")][0]])
    cls_ood_r = np.concatenate([ood_data[("mass_shift", "classical")][1], ood_data[("held_out", "classical")][1]])
    res_ood_m = np.concatenate([ood_data[("mass_shift", "residual_on")][0], ood_data[("held_out", "residual_on")][0]])
    res_ood_r = np.concatenate([ood_data[("mass_shift", "residual_on")][1], ood_data[("held_out", "residual_on")][1]])

    cls_slope, cls_int, cls_r_all = fit_linear(cls_ood_m, cls_ood_r)
    res_slope, res_int, res_r_all = fit_linear(res_ood_m, res_ood_r)

    _, _, r_cls_ms = fit_linear(*ood_data[("mass_shift", "classical")])
    _, _, r_cls_ho = fit_linear(*ood_data[("held_out", "classical")])
    _, _, r_res_ms = fit_linear(*ood_data[("mass_shift", "residual_on")])
    _, _, r_res_ho = fit_linear(*ood_data[("held_out", "residual_on")])

    mean_cls_ms = float(ood_data[("mass_shift", "classical")][1].mean())
    mean_cls_ho = float(ood_data[("held_out", "classical")][1].mean())
    mean_drop = float(cls_ood_r.mean() - res_ood_r.mean())
    ms_ho_rel_diff = 100.0 * abs(mean_cls_ms - mean_cls_ho) / mean_cls_ms

    # Print numerical verification summary
    print("=== Fig 5 Numerical Verification ===")
    print(f"Ideal rigid-body ceiling : m*_theory = {m_theory:.3f} kg (Kz={args.kz:.1f} N/m, dz_max={delta_z_max:.3f} m)")
    print(f"Classical empirical cut  : max(PASS)={cls_max_p:.4f}, min(FAIL)={cls_min_f:.4f}, mid={m_cls:.3f} kg, overlap={cls_ov}")
    print(f"Residual ON empirical cut: max(PASS)={res_max_p:.4f}, min(FAIL)={res_min_f:.4f}, mid={m_res:.3f} kg, overlap={res_ov}")
    print(
        f"Paired episodes (n=384)  : both_pass={len(paired_points['both_pass'])}, "
        f"cls_only={len(paired_points['cls_only'])}, both_fail={len(paired_points['both_fail'])}"
    )
    print(f"OOD Classical OLS        : y = {cls_slope:.1f}*m + {cls_int:.1f} | r_all={cls_r_all:+.3f} (ms={r_cls_ms:+.3f}, ho={r_cls_ho:+.3f})")
    print(f"OOD Residual ON OLS      : y = {res_slope:.1f}*m + {res_int:.1f} | r_all={res_r_all:+.3f} (ms={r_res_ms:+.3f}, ho={r_res_ho:+.3f})")
    print(f"OOD Mean Return Gap      : Classical={cls_ood_r.mean():.1f}, Residual ON={res_ood_r.mean():.1f}, delta=-{mean_drop:.1f}")
    print(f"Mass shift vs Held-out   : Classical mean={mean_cls_ms:.1f} vs {mean_cls_ho:.1f} (diff={ms_ho_rel_diff:.2f}%)")

    # Configure figure
    configure_style()
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.2, 4.9), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )
    fig.subplots_adjust(wspace=0.24)

    c_pass = "#009E73"      # bluish green (Okabe-Ito)
    c_cls_only = "#E69F00"  # orange (Okabe-Ito)
    c_fail = "#CC3311"      # vermilion/red
    c_cls = "#0072B2"       # blue (Okabe-Ito)
    c_res = "#D55E00"       # dark orange/vermilion (Okabe-Ito)
    c_theory = "#222222"

    # ---------------- Panel (a): (mass_kg, friction) Failure Boundary ----------------
    # Shade infeasible region beyond closed-form rigid-body ceiling
    ax1.axvspan(m_theory, 2.20, color="#F4E6E6", alpha=0.55, zorder=0)
    # Shade residual degradation band between m_res and m_cls
    ax1.axvspan(m_res, m_cls, color="#FFF3D6", alpha=0.65, zorder=0)

    # Regime bounding boxes
    for cond, (m0, m1, f0, f1, label, (lx, ly)) in REGIME_BOXES.items():
        rect = patches.Rectangle(
            (m0, f0),
            m1 - m0,
            f1 - f0,
            linewidth=0.95,
            edgecolor="#666666",
            facecolor="none",
            linestyle=":",
            zorder=1,
        )
        ax1.add_patch(rect)
        ax1.text(
            lx,
            ly,
            label,
            fontsize=8.0,
            color="#333333",
            fontweight="bold",
            va="top",
            ha="left",
            bbox={"boxstyle": "round,pad=0.14", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
            zorder=4,
        )

    # Scatter paired episodes
    def scatter_bucket(key: str, color: str, marker: str, label: str, size: float, z: int) -> None:
        pts = paired_points[key]
        if not pts:
            return
        xs, ys = zip(*pts)
        ax1.scatter(
            xs,
            ys,
            s=size,
            c=color,
            marker=marker,
            alpha=0.84,
            edgecolors="white",
            linewidths=0.4,
            label=label,
            zorder=z,
        )

    scatter_bucket("both_pass", c_pass, "o", f"Both PASS (n={len(paired_points['both_pass'])})", 24, 3)
    scatter_bucket("cls_only", c_cls_only, "s", f"Classical PASS / Residual FAIL (n={len(paired_points['cls_only'])})", 28, 4)
    scatter_bucket("both_fail", c_fail, "X", f"Both FAIL (n={len(paired_points['both_fail'])})", 26, 3)

    # Vertical threshold lines
    ax1.axvline(m_res, color=c_res, linestyle="--", linewidth=1.45, zorder=5)
    ax1.axvline(m_cls, color=c_cls, linestyle="--", linewidth=1.45, zorder=5)
    ax1.axvline(m_theory, color=c_theory, linestyle="-.", linewidth=1.45, zorder=5)

    # Staggered threshold callouts in top open whitespace (y > 0.185)
    bbox_kw = {"boxstyle": "round,pad=0.28", "facecolor": "white", "alpha": 0.94}
    ax1.annotate(
        f"Residual ON cut\n$m^* = {m_res:.3f}$ kg",
        xy=(m_res, 0.200),
        xytext=(1.17, 0.200),
        ha="right",
        va="center",
        fontsize=7.9,
        color=c_res,
        fontweight="bold",
        bbox={**bbox_kw, "edgecolor": c_res, "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": c_res, "lw": 1.0, "shrinkA": 2, "shrinkB": 2},
        zorder=6,
    )
    ax1.annotate(
        f"Classical cut\n$m^* = {m_cls:.3f}$ kg",
        xy=(m_cls, 0.238),
        xytext=(1.31, 0.238),
        ha="right",
        va="center",
        fontsize=7.9,
        color=c_cls,
        fontweight="bold",
        bbox={**bbox_kw, "edgecolor": c_cls, "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": c_cls, "lw": 1.0, "shrinkA": 2, "shrinkB": 2},
        zorder=6,
    )
    ax1.annotate(
        f"Ideal sag ceiling\n$m^*_{{\\mathrm{{theory}}}} = {m_theory:.3f}$ kg",
        xy=(m_theory, 0.244),
        xytext=(1.74, 0.244),
        ha="left",
        va="center",
        fontsize=7.9,
        color=c_theory,
        fontweight="bold",
        bbox={**bbox_kw, "edgecolor": c_theory, "linewidth": 0.8},
        arrowprops={"arrowstyle": "->", "color": c_theory, "lw": 1.0, "shrinkA": 2, "shrinkB": 2},
        zorder=6,
    )

    ax1.set_xlim(0.65, 2.16)
    ax1.set_ylim(0.002, 0.270)
    ax1.set_xlabel("Object Mass $m$ (kg)")
    ax1.set_ylabel("Object Friction Coefficient $\\mu$")
    ax1.set_title("(a) Friction-Invariant Mass Failure Boundary (Paired Episodes)", fontweight="bold", pad=38)
    ax1.grid(True, linestyle="-", alpha=0.22, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.022),
        ncol=3,
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.9,
        fontsize=7.8,
    )

    # ---------------- Panel (b): Linear Impedance Sag Regression ----------------
    # Classical: Mass shift (filled circle) & Held-out (hollow triangle)
    ax2.scatter(
        *ood_data[("mass_shift", "classical")],
        s=26,
        c=c_cls,
        marker="o",
        alpha=0.72,
        edgecolors="white",
        linewidths=0.35,
        label="Classical — Mass shift",
        zorder=3,
    )
    ax2.scatter(
        *ood_data[("held_out", "classical")],
        s=30,
        facecolors="none",
        edgecolors="#004C77",
        marker="^",
        alpha=0.85,
        linewidths=0.95,
        label="Classical — Held-out",
        zorder=4,
    )

    # Residual ON: Mass shift (filled circle) & Held-out (hollow triangle)
    ax2.scatter(
        *ood_data[("mass_shift", "residual_on")],
        s=26,
        c=c_res,
        marker="o",
        alpha=0.72,
        edgecolors="white",
        linewidths=0.35,
        label="Residual ON — Mass shift",
        zorder=3,
    )
    ax2.scatter(
        *ood_data[("held_out", "residual_on")],
        s=30,
        facecolors="none",
        edgecolors="#8C3B00",
        marker="^",
        alpha=0.85,
        linewidths=0.95,
        label="Residual ON — Held-out",
        zorder=4,
    )

    # OLS Regression Lines
    x_line = np.linspace(1.69, 2.11, 100)
    ax2.plot(x_line, cls_slope * x_line + cls_int, color="#003E63", linewidth=2.0, zorder=5)
    ax2.plot(x_line, res_slope * x_line + res_int, color="#8C3B00", linewidth=2.0, linestyle="--", zorder=5)

    # Annotate regression equations and Pearson r
    ax2.text(
        2.105,
        2090,
        f"Classical fit: $r = {cls_r_all:.3f}$\n"
        f"(MS: ${r_cls_ms:.3f}$, HO: ${r_cls_ho:.3f}$)",
        fontsize=8.0,
        color="#004C77",
        fontweight="bold",
        va="top",
        ha="right",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#EEF6FB", "edgecolor": c_cls, "linewidth": 0.8},
        zorder=6,
    )
    ax2.text(
        1.698,
        1055,
        f"Residual ON fit: $r = {res_r_all:.3f}$\n"
        f"(MS: ${r_res_ms:.3f}$, HO: ${r_res_ho:.3f}$)",
        fontsize=8.0,
        color="#8C3B00",
        fontweight="bold",
        va="bottom",
        ha="left",
        bbox={"boxstyle": "round,pad=0.28", "facecolor": "#FDF2EC", "edgecolor": c_res, "linewidth": 0.8},
        zorder=6,
    )

    # Vertical double arrow illustrating residual OOD degradation gap at m = 1.92 kg
    x_gap = 1.86
    y_cls_gap = cls_slope * x_gap + cls_int
    y_res_gap = res_slope * x_gap + res_int
    ax2.annotate(
        "",
        xy=(x_gap, y_res_gap + 18),
        xytext=(x_gap, y_cls_gap - 18),
        arrowprops={"arrowstyle": "<->", "color": "#222222", "lw": 1.35},
        zorder=6,
    )
    ax2.text(
        x_gap - 0.014,
        1635,
        f"$\\Delta$Return $= -{mean_drop:.0f}$\n(J1 drop + J2 drift)",
        fontsize=7.8,
        color="#222222",
        fontweight="bold",
        va="center",
        ha="right",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "white", "edgecolor": "#888888", "alpha": 0.94, "linewidth": 0.75},
        zorder=6,
    )

    # Footnote box noting 0/96 success & friction invariance
    ax2.text(
        0.985,
        0.025,
        f"All OOD regimes: 0/96 success ($z_{{\\mathrm{{eq}}}} < 0.10\\,\\mathrm{{m}}$)\n"
        f"Mass shift vs. Held-out mean diff: {ms_ho_rel_diff:.2f}%",
        transform=ax2.transAxes,
        fontsize=7.6,
        color="#333333",
        ha="right",
        va="bottom",
        bbox={"boxstyle": "round,pad=0.24", "facecolor": "#F7F7F7", "edgecolor": "#BBBBBB", "linewidth": 0.7},
        zorder=6,
    )

    ax2.set_xlim(1.68, 2.12)
    ax2.set_ylim(820, 2140)
    ax2.set_xlabel("Object Mass $m$ (kg)")
    ax2.set_ylabel("Episode Task Return (1440 steps)")
    ax2.set_title("(b) Linear Impedance Sag Under Unmodeled Payload (OOD)", fontweight="bold", pad=38)
    ax2.grid(True, linestyle="-", alpha=0.22, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.005),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=0.9,
        fontsize=7.8,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    png_path = args.output_dir / f"{args.stem}.png"
    pdf_path = args.output_dir / f"{args.stem}.pdf"
    fig.savefig(png_path, dpi=args.dpi)
    fig.savefig(pdf_path)
    plt.close(fig)

    print(f"\nSaved figures:\n  - {png_path}\n  - {pdf_path}")


if __name__ == "__main__":
    main()

