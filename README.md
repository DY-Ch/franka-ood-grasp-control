# Franka OOD Grasp Control

**First-principles OOD failure analysis, adaptive payload compensation, and residual RL control for Franka Panda grasping in Isaac Lab.**

---

## Project Lineage & Scope

This repository is an **independent post-course research and control-engineering extension** built on top of the frozen UCSD ECE 276C team benchmark ([`vincent8264/franka_impedance@v1.0-ece276c-submission`](https://github.com/vincent8264/franka_impedance/tree/v1.0-ece276c-submission), co-authored with Cheng-Yan Juang and teammates).

- **Inherited v1.0 Baseline:** Newton-backed Isaac Lab grasp-and-lift scene, shared effort-interface evaluation harness (Classical Cartesian Impedance, Direct PPO, and Residual PPO), and the 6-regime Controlled Benchmark dataset (576 paired evaluation episodes across 3 seeds).
- **Independent Extensions (This Repository):**
  1. **Phase 1 (Completed):** Closed-form physical dissection of the `0/96` OOD failure regimes (`Mass shift` and `Held-out`), friction-invariance proof, Residual RL torque-channel diagnosis, and literature positioning.
  2. **Phase 2 (In Progress):** Control-theoretic payload compensation (anti-windup Cartesian vertical integral action and online payload gravity estimation) under identical actuator limits.
  3. **Phase 3 (Planned):** History-conditioned Residual RL with implicit payload identification and OOD safety gating.

---

## OOD Failure Mode Analysis: Steady-State Impedance Sag

In the v1.0 Controlled Benchmark, both **Classical Cartesian Impedance** and **Residual PPO** dropped to **0/96 success** under `Mass shift` ($m \in [1.7, 2.1]\,\text{kg}$, $\mu \in [0.06, 0.22]$) and `Held-out` ($m \in [1.7, 2.1]\,\text{kg}$, $\mu \in [0.025, 0.045]$), while Residual ON also degraded on `Extreme` (`77/96` $\to$ `64/96`) and `Friction shift` (`96/96` $\to$ `75/96`).

Rather than low-friction finger slip or joint-torque saturation, episode-level diagnostics reveal that **unmodeled payload gravity acting against finite Cartesian vertical stiffness (Steady-State Impedance Sag)** is the sole governing bottleneck across all four shifted regimes.

![Fig 5: OOD Failure Boundary and Linear Impedance Sag](results/figures/controlled_benchmark/fig5_ood_failure_analysis.png)

### 1. Closed-Form Equilibrium Ceiling

In `scripts/franka_impedance/controllers/cartesian_impedance.py`, the arm gravity compensation models only the manipulator links—not the unknown cube mass $m$—and tracks a fixed commanded lift target $z_{\text{lift}} = 0.155\,\text{m}$ with fixed translational stiffness $K_z = 300.0\,\text{N/m}$. To clear the task threshold $z_{\text{req}} = 0.100\,\text{m}$ (`grasp_task.py:157`), the maximum tolerable static sag is $\Delta z_{\max} = 0.055\,\text{m}$:

$$z_{\text{eq}}(m) = z_{\text{lift}} - \frac{m g}{K_z}, \qquad m^*_{\text{theory}} = \frac{K_z (z_{\text{lift}} - z_{\text{req}})}{g} = \frac{300.0 \times 0.055}{9.81} = 1.682\,\text{kg}$$

Because $1.682\,\text{kg}$ sits **below** the lightest sample in both `Mass shift` and `Held-out` ($1.7005\,\text{kg}$), even an ideal no-slip rigid grasp cannot cross the $10\,\text{cm}$ success height. The cube remains suspended at $7.7\text{--}9.2\,\text{cm}$ for the full 1,440-step horizon, accumulating dense `lift_progress` reward without triggering success—explaining the high returns ($\sim 1609$) and near-perfect negative linearity ($r = -0.989$) with mass.

### 2. Zero-Overlap Empirical Boundaries & Friction Invariance

Pairing all 384 episodes across `Extreme`, `Friction shift`, `Mass shift`, and `Held-out` yields sharp, **zero-overlap mass cutoffs** that are invariant to object friction:

| Regime / Baseline | Mass Range (kg) | Friction $\mu$ | Classical Success | Residual ON Success | Critical Mass $m^*$ (Overlap = 0) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Ideal Rigid-Body Ceiling** ($K_z = 300\,\text{N/m}$) | — | $\infty$ | — | — | **$1.682\,\text{kg}$** (pure spring sag $= 5.50\,\text{cm}$) |
| **Extreme** | `[0.80, 1.60]` | `[0.050, 0.180]` | 77 / 96 | 64 / 96 | Classical: **$1.488\,\text{kg}$** (`[1.4832, 1.4928]`) |
| **Friction shift** | `[0.70, 1.50]` | `[0.025, 0.045]` | 96 / 96 | 75 / 96 | Residual ON: **$1.359\,\text{kg}$** (`[1.3523, 1.3662]`) |
| **Mass shift** | `[1.70, 2.10]` | `[0.060, 0.220]` | 0 / 96 | 0 / 96 | Mean return: `1609.7` (Classical) vs. `1227.4` (Residual) |
| **Held-out** | `[1.70, 2.10]` | `[0.025, 0.045]` | 0 / 96 | 0 / 96 | Mean return: `1607.8` (diff vs. Mass shift: **0.11%**) |

Key takeaways:
- **6.3 mm compliance loss in Classical Impedance:** Pure vertical spring sag accounts for $4.87\,\text{cm}$ (88.5%) of the $5.50\,\text{cm}$ budget at $m^* = 1.488\,\text{kg}$; the remaining $0.63\,\text{cm}$ comes from finger-pad compliance and minor wrist tilt ($K_{\text{rot}} = 25\,\text{Nm/rad}$). Peak arm torques stay well below the shared 50% actuator limit (~75% utilization), confirming headroom exists for active compensation.
- **Why Residual ON fails on `Friction shift` (`96/96` $\to$ `75/96`):** All 21 failures fall cleanly in $m \in [1.3829, 1.4832]\,\text{kg}$—the exact same boundary observed in `Extreme` (`13` failures). Under shifted states, the memoryless residual MLP injects opposing shoulder torque at **J1** and lateral drift at **J2**, reducing effective lift capacity by **$0.129\,\text{kg}$ ($\approx 1.27\,\text{N}$, $-8.7\%$)** and lowering OOD task return by **$-381.3$** on average.

---

## Phase 2 Results: Adaptive Payload Compensation Across All 6 Regimes

To eliminate steady-state impedance sag ($\Delta z = m g / K_z$) without stiffening contact approach or exceeding the shared **50% joint effort scale** (`43.50 Nm` J4 cap) and **35 N gripper closing effort**, two phase-gated vertical compensation laws (active only during `lift` and `hold`, `elapsed >= 486` steps at `120 Hz`) were evaluated on the identical 6-regime paired benchmark (`3 seeds x 32 envs = 96 episodes/regime`):

1. **`IntegralImpedanceGrasp` (`integral_impedance`)**: Vertical PID integral action ($K_{i,z} = 450\,\text{N/(m}\cdot\text{s)}$) with anti-windup clamping ($F_{z,\text{comp}} \in [-9.0, 28.0]\,\text{N}$).
2. **`AdaptivePayloadImpedanceGrasp` (`adaptive_payload`)**: First-order payload gravity disturbance observer ($\tau_g = 0.45\,\text{s}$, $\hat{F}_g \in [0, 28.0]\,\text{N}$) estimating online payload weight $\hat{m}g$ from quasi-static PD force balance.

![Phase 2 6-Regime Benchmark Comparison](results/figures/controlled_benchmark/fig6_phase2_adaptation_comparison.png)

| Benchmark Regime | Mass / Friction Range | `classical` (v1.0) | `residual_on` (v1.0) | `integral_impedance` (Phase 2) | `adaptive_payload` (Phase 2) | Peak J4 Torque (`int` / `adap`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nominal`** (ID) | `0.1-0.5 kg` / `0.20-0.80` | 96/96 (100.0%) | 96/96 (100.0%) | **96/96 (100.0%)** | **96/96 (100.0%)** | `29.77` / `29.77 Nm` |
| **`hard`** (ID) | `0.5-1.3 kg` / `0.08-0.25` | 96/96 (100.0%) | 96/96 (100.0%) | **96/96 (100.0%)** | **96/96 (100.0%)** | `30.02` / `30.03 Nm` |
| **`extreme`** (High Mass) | `0.8-1.6 kg` / `0.05-0.18` | 77/96 (80.2%) | 75/96 (78.1%) | **96/96 (100.0%)** | **96/96 (100.0%)** | `31.64` / `31.69 Nm` |
| **`friction_shift`** (OOD $\mu$) | `0.7-1.5 kg` / `0.025-0.045` | 96/96 (100.0%) | 90/96 (93.8%) | **96/96 (100.0%)** | **96/96 (100.0%)** | `31.10` / `31.14 Nm` |
| **`mass_shift`** (OOD $m$) | `1.7-2.1 kg` / `0.06-0.22` | 0/96 (0.0%) | 0/96 (0.0%) | **96/96 (100.0%)** | **96/96 (100.0%)** | `34.29` / `34.19 Nm` |
| **`held_out`** (OOD $m, \mu$) | `1.7-2.1 kg` / `0.025-0.045` | 0/96 (0.0%) | 0/96 (0.0%) | **96/96 (100.0%)** | **96/96 (100.0%)** | `34.29` / `34.18 Nm` |

* **Key Takeaways**: Both adaptive controllers achieve **576/576 (100.0%)** across all six regimes while keeping peak elbow torque at `34.18-34.29 Nm` (21% headroom below the `43.50 Nm` 50% benchmark ceiling) and preserving compliant pre-grasp approach without overshoot on light or low-friction objects.

## Phase 3 Results: History-Conditioned OOD-Safe Residual RL

Building on the Phase 2 `adaptive_payload` gravity disturbance observer, **Phase 3** resolves OOD residual policy degradation (`78.1%` on `extreme`, `93.8%` on `friction_shift`, `0.0%` on `mass_shift`/`held_out` in v1.0) through three architectural upgrades:

1. **Adaptive Gravity-Compensated Base (`base_controller="adaptive_payload"`)**: Decouples quasi-static payload gravity estimation ($\hat{F}_g$) from learned transient dynamics compensation.
2. **Short-Horizon Proprioceptive History Buffer (`170-D` Observation)**: Appends an 8-frame strided ring buffer (`16` control steps @ `120 Hz`, stride `2`, `14` features/frame: body-frame target position error $\mathbf{e}_p^b$, end-effector linear velocity $\mathbf{v}_{ee}^b$, normalized baseline arm torques $\mathbf{u}_{\text{base}}^{\text{arm}}$, and normalized payload estimate $\hat{F}_g / 30$) for online inertial and friction identification.
3. **Directional Effort Safety Gate**: Projects residual arm torques via the damped task-space Jacobian pseudoinverse onto an upward-safe half-space ($\Delta F_{z,\text{res}} \ge -2.0\,\text{N}$) and enforces monotonic grip reinforcement ($\Delta u_{\text{grip}} \le 0$) during `lift` and `hold` (`elapsed >= 486`).

![Phase 3 6-Regime Ablation Comparison](results/figures/controlled_benchmark/fig7_phase3_ablation_comparison.png)

| Benchmark Regime | `residual_on` (v1.0) | `adaptive_payload` (Phase 2) | P3 Ablation: `Base Only` | P3 Ablation: `+History` | **`Phase 3 Full` (`+History +Gate`)** | Mean Steps (`P2` -> `P3 Full`) | J4 RMS (`P2` -> `P3 Full`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`nominal`** (ID) | 96/96 (100.0%) | 96/96 (100.0%) | 96/96 (100.0%) | 96/96 (100.0%) | **96/96 (100.0%)** | `649.7` -> **`644.0`** | `22.58` -> `22.59 Nm` |
| **`hard`** (ID) | 96/96 (100.0%) | 96/96 (100.0%) | 96/96 (100.0%) | 96/96 (100.0%) | **96/96 (100.0%)** | `656.2` -> **`647.1`** | `23.22` -> **`23.15 Nm`** |
| **`extreme`** (High Mass) | 75/96 (78.1%) | 96/96 (100.0%) | 96/96 (100.0%) | 96/96 (100.0%) | **96/96 (100.0%)** | `659.8` -> **`649.4`** | `23.53` -> **`23.43 Nm`** |
| **`friction_shift`** (OOD $\mu$) | 90/96 (93.8%) | 96/96 (100.0%) | 96/96 (100.0%) | 96/96 (100.0%) | **96/96 (100.0%)** | `658.6` -> **`648.6`** | `23.43` -> **`23.33 Nm`** |
| **`mass_shift`** (OOD $m$) | 0/96 (0.0%) | 96/96 (100.0%) | 96/96 (100.0%) | 96/96 (100.0%) | **96/96 (100.0%)** | `669.8` -> **`659.3`** | `24.32` -> **`24.16 Nm`** |
| **`held_out`** (OOD $m, \mu$) | 0/96 (0.0%) | 96/96 (100.0%) | 96/96 (100.0%) | 96/96 (100.0%) | **96/96 (100.0%)** | `669.8` -> **`659.3`** | `24.32` -> **`24.16 Nm`** |

* **Ablation Takeaways**: Combining the adaptive observer with 16-step proprioceptive history and directional safety gating achieves **576/576 (100.0%)** contact-verified success across all six regimes, accelerates completion across every regime (`-5.7` to `-10.5` steps vs. Phase 2), lowers full-episode J4 RMS torque across all five loaded regimes (`23.15-24.16 Nm`), and keeps peak elbow torque at `35.52 Nm` (`18.3%` below the `43.50 Nm` 50% benchmark ceiling).

### Single-Episode Time-Series Comparison (2.10 kg Held-Out Payload)

To illustrate the closed-loop transient mechanism behind the 6-regime benchmark results, **Fig. 8** compares step-by-step rollouts of **v1.0 Classical Base**, **Phase 2 Adaptive Base**, and **Phase 3 Full** on a paired `2.10 kg` (`held_out`, $\mu = 0.035$) episode:

![Single-Episode 2.10 kg Trajectory Comparison](results/figures/controlled_benchmark/fig8_phase3_trajectory_comparison.png)

* **Eliminating Steady-State Gravity Sag (`Panel A`)**: Without online payload estimation, `v1.0 Classical Base` stalls at `0.083 m` (below the `0.10 m` clearance threshold) until the `11.99 s` timeout. Both `Phase 2` (`5.51 s` / `662` steps) and `Phase 3 Full` (`5.52 s` / `663` steps) lift smoothly past `0.10 m` and complete the `0.5 s` contact-verified hold.
* **Observer-Residual Load Sharing (`Panel B`)**: Once the lift phase begins at `t = 4.05 s`, the first-order payload observer ($\tau_g = 0.45\,\text{s}$) ramps up without disturbing pre-grasp compliance; `Phase 3 Full` settles at a lower observer estimate (`10.95 N` vs. `14.08 N` in Phase 2) because learned residual feedforward directly shares the `20.60 N` gravitational load.
* **Bounded Actuation Effort (`Panel C`)**: Residual feedforward accelerates initial lift while keeping elbow (`J4`) peak torque (`34.97 Nm`) well below the `43.50 Nm` (`50%`) benchmark ceiling and lowering full-episode J4 RMS effort (`24.40 Nm` vs. `24.50 Nm` in Phase 2).

## Literature Context

These empirical findings directly connect our benchmark to three established lines of robotics and robot-learning literature:

1. **Classical Impedance & Adaptive Gravity Compensation** *(Hogan, 1985; Slotine & Li, 1987)*:
   A fixed-gain Cartesian PD impedance controller trades steady-state positioning accuracy for compliance, inevitably exhibiting static droop $\Delta z = mg/K_z$ under unmodeled loads. Eliminating this error without excessively stiffening contact interaction requires either bounded integral action (PID impedance with anti-windup) or an online payload/disturbance observer that feeds forward $\hat{m}g$.
2. **Residual Policy Learning Under Distribution Shift** *(Johannink et al., ICRA 2019; Silver et al., 2018)*:
   Residual RL accelerates learning around a nominal controller, but an unconstrained additive policy trained on in-distribution dynamics can degrade safety margins when queried out-of-distribution. Our paired ablation quantifies this mechanism concretely: residual perturbations actively oppose the base controller's lifting axis (J1) and shift the deterministic payload cutoff downward by 8.7%.
3. **Dynamics Randomization & History-Conditioned Adaptation** *(Peng et al., ICRA 2018; Kumar et al., RSS 2021 — RMA)*:
   A single-frame MLP observing instantaneous proprioception cannot reliably disambiguate unknown payload mass from transient tracking error. Bridging the OOD gap with learning-based controllers requires either explicit system identification or a short-horizon state-action history encoder (RMA-style latent extrinsics) paired with trust-region / directional safety constraints on residual authority.

---

## Roadmap

- [x] **Phase 1 — OOD Failure Mode Dissection & Verification**
  - [x] Episode-level diagnostic pipeline (`scripts/analyze_ood_failures.py`)
  - [x] Closed-form impedance sag proof ($K_z = 300\,\text{N/m}$, $m^*_{\text{theory}} = 1.682\,\text{kg}$) & zero-overlap boundary plot (`scripts/plot_ood_failure_analysis.py` $\to$ Fig 5)
  - [x] Literature positioning and frozen baseline separation
- [ ] **Phase 2 — Adaptive Classical Control (Target: Resolve `0/96` on `Mass shift` & `Held-out`)**
  - [ ] Anti-windup Cartesian vertical integral action (PID Impedance) in `cartesian_impedance.py`
  - [ ] Online payload mass / vertical wrench observer (adaptive gravity feedforward)
  - [ ] Controlled 6-regime benchmark re-evaluation under identical 50% arm effort & 35 N gripper limits
- [ ] **Phase 3 — OOD-Safe History-Conditioned Residual RL**
  - [ ] Short-horizon proprioceptive history encoder for implicit payload estimation
  - [ ] Directional / norm-bounded OOD residual safety gating to prevent J1 lift degradation

---

## Reproducing Phase 1 Diagnostics & Figures

The Phase 1 OOD failure analysis and Fig 5 generation run purely on the included benchmark evaluation JSONs (standard Python with `numpy` and `matplotlib`; no Isaac Lab runtime required):

```bash
# 1. Print Coulomb safety factors, return correlations, and joint torque diagnostics
python scripts/analyze_ood_failures.py

# 2. Reproduce Fig 5 (PNG + PDF) and print numerical verification
python scripts/plot_ood_failure_analysis.py
```

Baseline v1.0 figures (`fig1`–`fig4`) and full controlled benchmark logs remain available in `results/figures/controlled_benchmark/` and `results/controlled_benchmark/`. For Isaac Lab simulator setup, training, and full 6-regime rollout protocols, see [`docs/controlled_benchmark_execution.md`](docs/controlled_benchmark_execution.md).

---

## Repository Layout

```text
franka-ood-grasp-control/
├── docs/                                # Inherited v1.0 benchmark plan & execution docs
├── results/
│   ├── controlled_benchmark/            # 6-regime evaluation JSONs & training logs
│   └── figures/controlled_benchmark/    # Fig 1–4 (v1.0) & Fig 5 (OOD sag analysis)
├── scripts/
│   ├── analyze_ood_failures.py          # [Phase 1] Episode-level OOD failure dissector
│   ├── plot_ood_failure_analysis.py     # [Phase 1] Fig 5 boundary & sag regression script
│   ├── eval_controlled_benchmark.py     # Shared-interface evaluation runner
│   └── franka_impedance/                # Scene, controllers, RL envs, and PPO harness
└── tests/                               # Unit & protocol regression tests
```

---

## License

This project is released under the [MIT License](LICENSE).
