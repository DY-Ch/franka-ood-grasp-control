"""Dissect Fig 4 OOD failure modes (mass_shift & held_out vs extreme/friction_shift)."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
G = 9.81

SKIP_FILENAMES = {
    "summary.json",
    "suite.json",
    "checkpoints.json",
    "run_config.json",
    "progress.json",
    "config.json",
}

MASS_KEYS = ("mass_kg", "mass", "object_mass", "cube_mass", "sampled_mass")
FRICTION_KEYS = ("friction", "object_friction", "cube_friction", "sampled_friction")


def pick_float(record: dict[str, Any], keys: tuple[str, ...]) -> float | None:
    for k in keys:
        v = record.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            return float(v)
    return None


def pearson_r(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 2:
        return None
    mx, my = statistics.mean(xs), statistics.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return num / (dx * dy)


def flatten_stats(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_stats(v, key))
    elif isinstance(obj, list):
        nums = [float(x) for x in obj if isinstance(x, (int, float)) and not isinstance(x, bool)]
        if len(nums) == len(obj) and nums:
            for idx, val in enumerate(nums):
                out[f"{prefix}[{idx}]"] = val
    elif isinstance(obj, (int, float)) and not isinstance(obj, bool) and math.isfinite(obj):
        out[prefix] = float(obj)
    return out


def infer_tag(
    data: dict[str, Any],
    path: Path,
    field_names: tuple[str, ...],
    candidates: tuple[str, ...],
) -> str:
    for container in (data, data.get("job"), data.get("controlled_benchmark")):
        if isinstance(container, dict):
            for f in field_names:
                v = container.get(f)
                if isinstance(v, str) and v.strip():
                    return v.strip().lower()
    path_str = str(path).lower()
    for c in candidates:
        if c in path_str:
            return c
    return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--eval-root",
        type=Path,
        default=REPO_ROOT / "results" / "controlled_benchmark" / "evaluations",
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        default=["classical_20261205", "residual_20261205"],
        help="Evaluation suite folders to analyze (default: Fig 4 controllers).",
    )
    parser.add_argument(
        "--conditions",
        nargs="+",
        default=["extreme", "friction_shift", "mass_shift", "held_out"],
    )
    parser.add_argument("--gripper-n", type=float, default=35.0)
    parser.add_argument("--slip-margin", type=float, default=1.3)
    args = parser.parse_args()

    target_suites = {s.lower() for s in args.suites}
    target_conds = {c.lower() for c in args.conditions}

    ep_groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    stat_groups: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    ranges_seen: dict[str, tuple[Any, Any]] = {}

    for path in sorted(args.eval_root.rglob("*.json")):
        if path.name in SKIP_FILENAMES:
            continue
        rel = path.relative_to(args.eval_root)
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
        key = (cond, ctrl)
        ep_groups[key].extend(episodes)
        ranges_seen[cond] = (data.get("mass_range_kg"), data.get("friction_range"))

        for section in ("contact_statistics", "effort_statistics", "residual_statistics"):
            sub = data.get(section)
            if isinstance(sub, dict):
                for flat_k, val in flatten_stats(sub, section).items():
                    stat_groups[key][flat_k].append(val)

    cond_order = [c.lower() for c in args.conditions]
    ctrl_order = ["classical", "residual_off", "residual_on"]

    print("=== Condition Physical Ranges & Coulomb Safety Factor (F_N = %.1f N) ===" % args.gripper_n)
    for cond in cond_order:
        # Use classical episodes as canonical paired draw reference
        eps = ep_groups.get((cond, "classical")) or next(
            (v for (c, _), v in ep_groups.items() if c == cond), []
        )
        if not eps:
            continue
        masses = [pick_float(e, MASS_KEYS) for e in eps]
        frics = [pick_float(e, FRICTION_KEYS) for e in eps]
        pairs = [(m, mu) for m, mu in zip(masses, frics) if m is not None and mu is not None]
        sfs = [(2.0 * mu * args.gripper_n) / (m * G) for m, mu in pairs]
        n = len(pairs)
        infeasible = sum(sf < 1.0 for sf in sfs)
        marginal = sum(1.0 <= sf < args.slip_margin for sf in sfs)
        feasible = sum(sf >= args.slip_margin for sf in sfs)
        m_rng, f_rng = ranges_seen.get(cond, (None, None))
        print(f"\n[{cond}] range: mass={m_rng} kg, friction={f_rng} (n={n})")
        print(
            f"  SF = 2*mu*F_N/(m*g) : min={min(sfs):.3f}, median={statistics.median(sfs):.3f}, max={max(sfs):.3f}"
        )
        print(
            f"  Coulomb split       : SF < 1.0 (static slip)={infeasible}/{n} ({100*infeasible/n:.1f}%) | "
            f"1.0 <= SF < {args.slip_margin:.1f} (marginal)={marginal}/{n} ({100*marginal/n:.1f}%) | "
            f"SF >= {args.slip_margin:.1f} (feasible)={feasible}/{n} ({100*feasible/n:.1f}%)"
        )

    print("\n=== Per-Controller Return Correlations & Top-Level Diagnostics (mean across 3 seeds) ===")
    for cond in cond_order:
        print(f"\n==================== {cond.upper()} ====================")
        for ctrl in ctrl_order:
            key = (cond, ctrl)
            eps = ep_groups.get(key)
            if not eps:
                continue
            succ = sum(bool(e.get("contact_verified_success")) for e in eps)
            rets = [float(e["task_return"]) for e in eps]
            masses = [float(e["mass_kg"]) for e in eps]
            frics = [float(e["friction"]) for e in eps]
            r_mass = pearson_r(masses, rets)
            r_fric = pearson_r(frics, rets)
            r_mass_s = f'{r_mass:+.3f}' if r_mass is not None else 'N/A'
            r_fric_s = f'{r_fric:+.3f}' if r_fric is not None else 'N/A'
            print(
                f"\n  [{ctrl}] success={succ}/{len(eps)} | "
                f"return={statistics.mean(rets):.1f} (std={statistics.stdev(rets):.1f}) | "
                f"corr(ret, mass)={r_mass_s} | corr(ret, fric)={r_fric_s}"
            )
            stats = stat_groups.get(key, {})
            for stat_k in sorted(stats):
                vals = stats[stat_k]
                print(f"    {stat_k:<58s}: {statistics.mean(vals):10.4f}")


if __name__ == "__main__":
    main()
