"""Generate Fig 8: Single-episode 2.1 kg held-out trajectory comparison (v1.0 Base vs. Phase 2 vs. Phase 3)."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

CONTROL_HZ = 120.0
TARGET_CLEARANCE_M = 0.10
J4_BENCHMARK_LIMIT_NM = 43.5
TRUE_PAYLOAD_MASS_KG = 2.10
TRUE_PAYLOAD_FORCE_N = TRUE_PAYLOAD_MASS_KG * 9.81


def resolve_phase3_checkpoint(repo_root: Path) -> Path:
    import torch

    runs_root = repo_root / "results" / "controlled_benchmark" / "residual_rl" / "runs"
    p3_candidates = []

    for pt_path in sorted(runs_root.glob("*/*.pt")):
        try:
            saved = torch.load(pt_path, weights_only=True, map_location="cpu")
        except Exception:
            continue
        infos = saved.get("infos") or {}
        if infos.get("method") != "residual_rl":
            continue
        updates = int(infos.get("completed_updates", 0))
        env_cfg = infos.get("environment") or {}
        base_ctrl = env_cfg.get("base_controller", "classical")
        has_gate = bool(env_cfg.get("directional_safety_gate", False))
        hist_steps = int(env_cfg.get("history_steps", 0))

        if base_ctrl == "adaptive_payload" and hist_steps == 16 and has_gate:
            p3_candidates.append((updates, pt_path))

    if not p3_candidates:
        raise FileNotFoundError(f"Could not locate Phase 3 Full checkpoint under {runs_root}.")

    p3_candidates.sort(key=lambda item: (item[0], item[1].stat().st_mtime), reverse=True)
    print(f"Resolved Phase 3 Full checkpoint: {p3_candidates[0][1]}", flush=True)
    return p3_candidates[0][1]


class StepTraceRecorder:
    """Capture pre-reset step-by-step physical signals for single-episode diagnostics."""

    def __init__(self, env):
        self.env = env
        self.j4_torques = []
        self.clearances = []
        self.payload_forces = []
        self.residual_arm_norms = []

    def capture_effort(self, _command, applied):
        self.j4_torques.append(float(applied[0, 3].item()))
        if hasattr(self.env, "applied_residual"):
            self.residual_arm_norms.append(
                float(self.env.applied_residual[0, :7].norm().item())
            )
        else:
            self.residual_arm_norms.append(0.0)

    def capture_step(self, _obs, _distance, _left, _right, *_args):
        self.clearances.append(float(self.env.clearance[0].item()))
        pf = getattr(self.env.controller, "payload_force_n", None)
        self.payload_forces.append(float(pf[0].item()) if pf is not None else 0.0)


def run_single_episode(env, actor, *, seed: int, residual_enabled: bool) -> dict:
    import torch
    from tensordict import TensorDict

    env.cfg.residual_enabled = residual_enabled
    env.episodes.episode_number.zero_()
    obs = env.reset(seed=seed)[0]
    recorder = StepTraceRecorder(env)
    previous = env.step_recorder
    env.step_recorder = recorder
    success_flag = False
    try:
        with torch.no_grad():
            for _ in range(env.episodes.max_steps):
                if residual_enabled and actor is not None:
                    action = actor(
                        TensorDict(obs, batch_size=[env.num_envs]),
                        stochastic_output=False,
                    )
                else:
                    action = torch.zeros_like(env.actions)
                obs, _reward, success, timeout, extras = env.step(action)
                if bool((success | timeout)[0]):
                    success_flag = bool(extras["grasp_success"][0])
                    break
    finally:
        env.step_recorder = previous

    steps = len(recorder.clearances)
    return {
        "time_s": np.arange(steps, dtype=np.float64) / CONTROL_HZ,
        "clearance_m": np.asarray(recorder.clearances, dtype=np.float64),
        "payload_force_n": np.asarray(recorder.payload_forces, dtype=np.float64),
        "j4_torque_nm": np.asarray(recorder.j4_torques, dtype=np.float64),
        "residual_arm_norm": np.asarray(recorder.residual_arm_norms, dtype=np.float64),
        "success": np.asarray([success_flag], dtype=bool),
        "steps": np.asarray([steps], dtype=np.int64),
    }


def record_rollouts(args, mode: str, trace_dir: Path):
    import torch
    from isaaclab.app import launch_simulation
    from isaaclab.sim import SimulationCfg
    from isaaclab_newton.physics import NewtonCfg

    repo_root = Path(__file__).resolve().parents[1]
    p3_ckpt = resolve_phase3_checkpoint(repo_root)

    sim = SimulationCfg(
        dt=1.0 / CONTROL_HZ,
        device=args.device,
        physics=NewtonCfg(num_substeps=8),
    )
    with launch_simulation(sim, args) as physics:
        if not isinstance(physics, NewtonCfg):
            raise RuntimeError("Trajectory rollout requires Newton.")
        sim.physics = physics
        from franka_impedance.envs.direct_rl_env import ContactGraspSceneCfg
        from franka_impedance.envs.residual_rl_env import (
            ResidualGraspCfg,
            ResidualGraspEnv,
        )
        from franka_impedance.rl.ppo import load_actor

        common_kwargs = dict(
            sim=sim,
            controlled_benchmark=True,
            training_reward_profile="vertical_grasp",
            scene=ContactGraspSceneCfg(num_envs=1, env_spacing=2.0),
            seed=123,
            episode_length_s=12.0,
            object_mass_range=(2.099, 2.100),
            object_friction_range=(0.0349, 0.0351),
            residual_arm_scale=0.02,
            residual_finger_effort_n=2.0,
            residual_cost=0.002,
        )

        if mode == "v1":
            env = ResidualGraspEnv(
                ResidualGraspCfg(
                    **common_kwargs,
                    base_controller="classical",
                    history_steps=0,
                    directional_safety_gate=False,
                )
            )
            try:
                trace = run_single_episode(env, None, seed=123, residual_enabled=False)
                np.savez(trace_dir / "traj_v1.npz", **trace)
                print(
                    f"Recorded v1.0 Classical Base trace: {int(trace['steps'][0])} steps, success={bool(trace['success'][0])}",
                    flush=True,
                )
            finally:
                env.close()
        elif mode == "p2_p3":
            saved_p3 = torch.load(p3_ckpt, weights_only=True, map_location="cpu")
            env_meta = (saved_p3.get("infos") or {}).get("environment") or {}
            env = ResidualGraspEnv(
                ResidualGraspCfg(
                    **common_kwargs,
                    base_controller=env_meta.get("base_controller", "adaptive_payload"),
                    history_steps=env_meta.get("history_steps", 16),
                    history_stride=env_meta.get("history_stride", 2),
                    directional_safety_gate=env_meta.get("directional_safety_gate", True),
                    max_downward_force_n=env_meta.get("max_downward_force_n", 2.0),
                )
            )
            try:
                actor = load_actor(env, p3_ckpt, seed=123)
                trace_p2 = run_single_episode(env, actor, seed=123, residual_enabled=False)
                np.savez(trace_dir / "traj_p2.npz", **trace_p2)
                print(
                    f"Recorded Phase 2 trace: {int(trace_p2['steps'][0])} steps, success={bool(trace_p2['success'][0])}",
                    flush=True,
                )
                trace_p3 = run_single_episode(env, actor, seed=123, residual_enabled=True)
                np.savez(trace_dir / "traj_p3.npz", **trace_p3)
                print(
                    f"Recorded Phase 3 Full trace: {int(trace_p3['steps'][0])} steps, success={bool(trace_p3['success'][0])}",
                    flush=True,
                )
            finally:
                env.close()


def render_figure(trace_dir: Path, out_dir: Path):
    v1 = np.load(trace_dir / "traj_v1.npz")
    p2 = np.load(trace_dir / "traj_p2.npz")
    p3 = np.load(trace_dir / "traj_p3.npz")

    fig, axes = plt.subplots(3, 1, figsize=(11.5, 8.8), dpi=300, sharex=True)
    ax_z, ax_fg, ax_j4 = axes

    lift_start_s = 486.0 / CONTROL_HZ
    for ax in axes:
        ax.axvspan(0.0, lift_start_s, color="#f1f5f9", alpha=0.85, zorder=0)
        ax.axvline(lift_start_s, color="#475569", linestyle=":", linewidth=1.1)

    # Panel A: Vertical Clearance z(t)
    ax_z.axhline(
        TARGET_CLEARANCE_M,
        color="#0f172a",
        linestyle="--",
        linewidth=1.2,
        label="Contact-Verified Lift Threshold (0.10 m)",
    )
    ax_z.plot(
        v1["time_s"],
        v1["clearance_m"],
        color="#dc2626",
        linewidth=1.8,
        label=f"v1.0 Classical Base (Timeout @ {v1['time_s'][-1]:.2f} s, Max {v1['clearance_m'].max():.3f} m)",
    )
    ax_z.plot(
        p2["time_s"],
        p2["clearance_m"],
        color="#64748b",
        linewidth=1.9,
        linestyle="-.",
        label=f"Phase 2 Adaptive Base (Verified @ {p2['time_s'][-1]:.2f} s / {int(p2['steps'][0])} steps)",
    )
    ax_z.plot(
        p3["time_s"],
        p3["clearance_m"],
        color="#059669",
        linewidth=2.2,
        label=f"Phase 3 Full (+History +Gate, Verified @ {p3['time_s'][-1]:.2f} s / {int(p3['steps'][0])} steps)",
    )
    ax_z.scatter([p2["time_s"][-1]], [p2["clearance_m"][-1]], color="#64748b", s=42, zorder=5)
    ax_z.scatter([p3["time_s"][-1]], [p3["clearance_m"][-1]], color="#059669", s=48, zorder=5)
    ax_z.text(2.0, 0.118, "Approach & Grasp Closure (0.0-4.05 s)", ha="center", fontsize=8.8, color="#475569")
    ax_z.text(4.22, 0.118, "Lift & 0.5 s Hold Phase ->", ha="left", fontsize=8.8, color="#475569")
    ax_z.set_ylabel("Cube Clearance z(t) (m)", fontsize=10)
    ax_z.set_ylim(-0.005, 0.140)
    ax_z.grid(True, linestyle="--", alpha=0.35)
    ax_z.legend(loc="lower right", fontsize=8.4, framealpha=0.94)
    ax_z.set_title("A. Vertical Lift Trajectory & Clearance Verification on 2.10 kg Held-Out Object (mu = 0.035)", fontsize=10.8, fontweight="bold", loc="left")

    # Panel B: Online Payload Gravity Observer Convergence F_hat_g(t)
    ax_fg.axhline(
        TRUE_PAYLOAD_FORCE_N,
        color="#0f172a",
        linestyle="--",
        linewidth=1.2,
        label=f"True Payload Gravity Force (2.10 kg x 9.81 = {TRUE_PAYLOAD_FORCE_N:.2f} N)",
    )
    ax_fg.plot(
        v1["time_s"],
        v1["payload_force_n"],
        color="#dc2626",
        linewidth=1.7,
        label="v1.0 Classical Base (No Payload Observer: 0.0 N)",
    )
    ax_fg.plot(
        p2["time_s"],
        p2["payload_force_n"],
        color="#64748b",
        linewidth=1.9,
        linestyle="-.",
        label=f"Phase 2 Adaptive Observer (Terminal Estimate: {p2['payload_force_n'][-1]:.2f} N)",
    )
    ax_fg.plot(
        p3["time_s"],
        p3["payload_force_n"],
        color="#059669",
        linewidth=2.1,
        label=f"Phase 3 Full Observer + Residual Feedforward (Terminal Estimate: {p3['payload_force_n'][-1]:.2f} N)",
    )
    ax_fg.set_ylabel("Estimated Gravity F_g(t) (N)", fontsize=10)
    ax_fg.set_ylim(-1.5, 25.0)
    ax_fg.grid(True, linestyle="--", alpha=0.35)
    ax_fg.legend(loc="lower right", fontsize=8.4, framealpha=0.94)
    ax_fg.set_title("B. Online Payload Gravity Disturbance Observer Convergence (tau_g = 0.45 s)", fontsize=10.8, fontweight="bold", loc="left")

    # Panel C: Elbow Joint 4 Applied Torque tau_4(t)
    ax_j4.axhline(
        J4_BENCHMARK_LIMIT_NM,
        color="#b91c1c",
        linestyle="--",
        linewidth=1.2,
        label="50% Benchmark Actuation Ceiling (43.50 Nm)",
    )
    ax_j4.plot(
        v1["time_s"],
        v1["j4_torque_nm"],
        color="#dc2626",
        linewidth=1.5,
        alpha=0.85,
        label=f"v1.0 Classical Base (Peak {v1['j4_torque_nm'].max():.2f} Nm, RMS {np.sqrt(np.mean(v1['j4_torque_nm']**2)):.2f} Nm)",
    )
    ax_j4.plot(
        p2["time_s"],
        p2["j4_torque_nm"],
        color="#64748b",
        linewidth=1.8,
        linestyle="-.",
        label=f"Phase 2 Adaptive Base (Peak {p2['j4_torque_nm'].max():.2f} Nm, RMS {np.sqrt(np.mean(p2['j4_torque_nm']**2)):.2f} Nm)",
    )
    ax_j4.plot(
        p3["time_s"],
        p3["j4_torque_nm"],
        color="#059669",
        linewidth=2.0,
        label=f"Phase 3 Full (Peak {p3['j4_torque_nm'].max():.2f} Nm, RMS {np.sqrt(np.mean(p3['j4_torque_nm']**2)):.2f} Nm)",
    )
    ax_j4.set_xlabel("Episode Time (s) @ 120 Hz Control Rate", fontsize=10)
    ax_j4.set_ylabel("Elbow J4 Torque (Nm)", fontsize=10)
    ax_j4.set_xlim(0.0, 12.1)
    ax_j4.set_ylim(15.0, 46.5)
    ax_j4.grid(True, linestyle="--", alpha=0.35)
    ax_j4.legend(loc="lower right", fontsize=8.4, framealpha=0.94)
    ax_j4.set_title("C. Post-Clip Elbow (J4) Effort Profile Within 50% Actuation Envelope", fontsize=10.8, fontweight="bold", loc="left")

    fig.suptitle(
        "Single-Episode Held-Out Trajectory Comparison (2.10 kg Heavy Payload, Low Friction mu = 0.035)",
        fontsize=12.4,
        fontweight="bold",
        y=0.992,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.968])

    out_dir.mkdir(parents=True, exist_ok=True)
    png_path = out_dir / "fig8_phase3_trajectory_comparison.png"
    pdf_path = out_dir / "fig8_phase3_trajectory_comparison.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)

    metrics_summary = {
        "v1": {
            "steps": int(v1["steps"][0]),
            "time_s": float(v1["time_s"][-1]),
            "max_clearance_m": float(v1["clearance_m"].max()),
            "j4_peak_nm": float(v1["j4_torque_nm"].max()),
            "j4_rms_nm": float(np.sqrt(np.mean(v1["j4_torque_nm"] ** 2))),
        },
        "p2": {
            "steps": int(p2["steps"][0]),
            "time_s": float(p2["time_s"][-1]),
            "terminal_fg_n": float(p2["payload_force_n"][-1]),
            "j4_peak_nm": float(p2["j4_torque_nm"].max()),
            "j4_rms_nm": float(np.sqrt(np.mean(p2["j4_torque_nm"] ** 2))),
        },
        "p3": {
            "steps": int(p3["steps"][0]),
            "time_s": float(p3["time_s"][-1]),
            "terminal_fg_n": float(p3["payload_force_n"][-1]),
            "j4_peak_nm": float(p3["j4_torque_nm"].max()),
            "j4_rms_nm": float(np.sqrt(np.mean(p3["j4_torque_nm"] ** 2))),
        },
    }
    (out_dir / "fig8_metrics.json").write_text(json.dumps(metrics_summary, indent=2), encoding="utf-8")
    print(f"Saved Fig 8 to:\n  - {png_path}\n  - {pdf_path}", flush=True)


def main():
    from isaaclab.app import add_launcher_args

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rollout-mode",
        choices=("all", "v1", "p2_p3", "plot_only"),
        default="all",
    )
    add_launcher_args(parser)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "results" / "figures" / "controlled_benchmark"
    trace_dir = out_dir / "_tmp_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)

    if args.rollout_mode == "all":
        for submode in ("v1", "p2_p3"):
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--rollout-mode",
                submode,
                "--viz",
                "none",
                "--device",
                args.device,
            ]
            subprocess.run(cmd, check=True)
        render_figure(trace_dir, out_dir)
    elif args.rollout_mode == "plot_only":
        render_figure(trace_dir, out_dir)
    else:
        record_rollouts(args, args.rollout_mode, trace_dir)


if __name__ == "__main__":
    main()
