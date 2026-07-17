"""Validate the 2026-07-16 knee-speed plant fix (damping 0.05 -> 0.017, assets/plen.py) BEFORE
spending any GPU time retraining. See HANDOFF.md "THE FIX" section 2 for the full spec and the
pass/fail thresholds this script's output must be checked against by hand.

Two independent modes, both avoiding the free-base falling-contamination artifact that corrupted
earlier open-loop probes (see the `open-loop-probe-falling-artifact` memory) -- Probe B pins the
base so there is no falling possible; Probe A intentionally tests real falling, but only reports
survival duration, not a velocity number.

Probe B (default) -- fixed-base (fix_root_link=True) PD tracking: drives the FULL-AMPLITUDE
reference open-loop (action = ref(phase) / action_scale, the same identity fk_foot_traj.py uses)
at a caller-chosen --kd, and reports whether the realized joint motion actually keeps up with the
commanded reference. This is the decisive probe: if tracking fails at kd=0.05 but passes at the
proposed kd=0.017, the plant-limit theory is confirmed; if kd=0.05 already passes, the whole
root-cause theory is wrong and this must be re-investigated before touching the plant.

Probe A (--stand) -- free-base zero-action stand test, DR on, reusing the exact stage-1 pass bar
(64/64 envs alive >= 8 s). Checks for underdamping instability at the new lower Kd (theoretical
concern: damping ratio drops from an estimated zeta~=1.0 at kd=0.05 to zeta~=0.3 at kd=0.017).
Run once WITHOUT --headless afterward for a GUI eyeball -- the quantitative pass/fail catches gross
falling, only the eye catches "technically standing but visibly buzzing at the knee."
"""

import argparse
import sys

from isaaclab.app import AppLauncher

import cli_args  # isort: skip

parser = argparse.ArgumentParser()
parser.add_argument("--task", type=str, default="PLEN-Flat-Direct-v0")
parser.add_argument("--agent", type=str, default="rsl_rl_cfg_entry_point")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--num_envs", type=int, default=None,
                     help="default 1 for tracking mode, 64 for --stand")
parser.add_argument("--kd", type=float, default=0.05,
                     help="leg actuator damping to force (tracking mode only; --stand uses the "
                          "cfg's nominal damping + DR instead, ignoring this flag)")
parser.add_argument("--stand", action="store_true",
                     help="Probe A: free-base zero-action stand test instead of Probe B tracking")
parser.add_argument("--warmup_cycles", type=int, default=1)
parser.add_argument("--measure_cycles", type=int, default=3)
parser.add_argument("--stand_seconds", type=float, default=10.0)
cli_args.add_rsl_rl_args(parser)
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
sys.argv = [sys.argv[0]] + hydra_args

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import torch
import gymnasium as gym

from isaaclab.envs import DirectRLEnvCfg
from isaaclab_tasks.utils.hydra import hydra_task_config
import PLEN_ISSAC.tasks  # noqa: F401

# assets/plen.py: EFFORT_LIMIT/velocity_limit_sim are the two independent PhysX drive caps; the
# saturated terminal speed the fix reasons about is EFFORT_LIMIT / damping. Kept here as a literal
# (not imported) because this probe must work even if assets/plen.py's damping already changed --
# it needs the fixed physical constant, not whatever the file currently says.
EFFORT_LIMIT = 0.18  # Nm, MG90S stall torque -- assets/plen.py effort_limit_sim
TORQUE_SAT_THRESHOLD = 0.175  # Nm, "essentially at the cap" per HANDOFF.md

# Semantic label per RAW joint name (plen_issac_env_cfg.py LEG_JOINT_NAMES, listed there as per-leg
# [hip_yaw, hip_roll, hip_pitch, knee, ankle_pitch, ankle_roll], right leg then left leg -- see
# HANDOFF.md "Key facts" for how this was read off the URDF chain). Keyed by name, NOT position:
# `Articulation.find_joints()` defaults to preserve_order=False, so `u._leg_dof_idx` (and therefore
# `u._gait_ref_table`'s column order) is in ARTICULATION order, not this list's literal order --
# confirmed empirically 2026-07-16 (real order interleaves l/r: hip_yaw, hip_yaw, hip_roll,
# hip_roll, hip_pitch, hip_pitch, knee, knee, ankle_pitch, ankle_pitch, ankle_roll, ankle_roll).
# Looking labels up by name below is correct regardless of that order.
_RAW_LEG_JOINT_NAMES = [
    "rb_servo_r_hip", "r_hip_r_thigh", "r_thigh_r_knee", "r_knee_r_shin", "r_shin_r_ankle", "r_ankle_r_foot",
    "lb_servo_l_hip", "l_hip_l_thigh", "l_thigh_l_knee", "l_knee_l_shin", "l_shin_l_ankle", "l_ankle_l_foot",
]
_SEMANTIC_LABELS = [
    "r_hip_yaw", "r_hip_roll", "r_hip_pitch", "r_knee", "r_ankle_pitch", "r_ankle_roll",
    "l_hip_yaw", "l_hip_roll", "l_hip_pitch", "l_knee", "l_ankle_pitch", "l_ankle_roll",
]
NAME_TO_LABEL = dict(zip(_RAW_LEG_JOINT_NAMES, _SEMANTIC_LABELS))


@hydra_task_config(args_cli.task, args_cli.agent)
def main(env_cfg: DirectRLEnvCfg, agent_cfg):
    env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    if args_cli.stand:
        num_envs = args_cli.num_envs if args_cli.num_envs is not None else 64
        env_cfg.scene.num_envs = num_envs
        # Probe A: real falling under DR-sampled damping is exactly what we're testing -- leave
        # events.actuator_gains (and everything else) at cfg defaults. EXCEPT RSI: the stage-1
        # pass bar (64/64 alive >= 8 s) was established from STANDING starts, before RSI existed;
        # cfg-default rsi_probability=0.7 would spawn most envs mid-gait with joint velocity and
        # measure "recover from a mid-swing yank", not "stand". Disable it for comparability.
        env_cfg.rsi_probability = 0.0
    else:
        num_envs = args_cli.num_envs if args_cli.num_envs is not None else 1
        env_cfg.scene.num_envs = num_envs
        env_cfg.rsi_probability = 0.0
        # tracking mode drives PURE action semantics (target = default + ref); residual_mode=True
        # would stack the env's own feedforward on top (default + 2*ref) -- force pure mode.
        env_cfg.residual_mode = False
        env_cfg.robot_cfg.spawn.articulation_props.fix_root_link = True
        env_cfg.robot_cfg.init_state.pos = (0.0, 0.0, 0.30)  # clear of ground, no contact/ground-clamp
        env_cfg.events.actuator_gains = None  # disable the DR event: damping stays exactly --kd
        env_cfg.robot_cfg.actuators["legs"].damping = args_cli.kd

    env = gym.make(args_cli.task, cfg=env_cfg)
    u = env.unwrapped
    dt = u.step_dt

    env.reset()

    # verify the damping that actually reached the actuator (guards both the --kd override path
    # and, in --stand mode, the DR-sampled range -- the PYTHONPATH/stale-code trap has bitten this
    # project before, so print what the sim is really using, not what we asked for).
    leg_damping = u.robot.actuators["legs"].damping
    print(f"[probe] actual leg damping in sim: min={leg_damping.min().item():.4f} "
          f"mean={leg_damping.mean().item():.4f} max={leg_damping.max().item():.4f}", flush=True)

    if args_cli.stand:
        run_stand_probe(env, u, dt)
    else:
        run_track_probe(env, u, dt)

    env.close()


def run_stand_probe(env, u, dt):
    num_envs = u.num_envs
    total_steps = round(args_cli.stand_seconds / dt)
    zero_act = torch.zeros((num_envs, u.cfg.action_space), device=u.device)
    u._commands[:] = 0.0  # isolate damping-stability from any gait-imitation term

    died_at = torch.full((num_envs,), -1.0, device=u.device)
    print(f"[probe-A] stand test: {num_envs} envs, {args_cli.stand_seconds:.1f}s "
          f"({total_steps} steps), DR on (nominal damping + damping_distribution_params from cfg)",
          flush=True)

    with torch.inference_mode():
        for step in range(total_steps):
            _, _, terminated, truncated, _ = env.step(zero_act)
            done = terminated | truncated
            t_now = (step + 1) * dt
            newly_dead = done & (died_at < 0)
            died_at[newly_dead] = t_now
            if (step + 1) % round(1.0 / dt) == 0:
                alive_now = int((died_at < 0).sum().item())
                print(f"[probe-A] t={t_now:5.1f}s  alive={alive_now}/{num_envs}", flush=True)

    alive_at_8s = int(((died_at < 0) | (died_at >= 8.0)).sum().item())
    print("\n[probe-A] ===== SUMMARY =====", flush=True)
    print(f"[probe-A] alive at 8.0s: {alive_at_8s}/{num_envs} "
          f"(PASS bar, from stage-1 validation: needs {num_envs}/{num_envs})", flush=True)
    if alive_at_8s < num_envs:
        fell = (died_at >= 0) & (died_at < 8.0)
        print(f"[probe-A] {int(fell.sum().item())} env(s) fell before 8s, "
              f"earliest at t={died_at[fell].min().item():.2f}s" if fell.any() else "", flush=True)
    verdict = "PASS" if alive_at_8s == num_envs else "FAIL"
    print(f"[probe-A] VERDICT: {verdict}", flush=True)
    if verdict == "FAIL":
        print("[probe-A] Do not proceed to training. Apply the mitigation ladder in HANDOFF.md "
              "(kd 0.017->0.022, then joint friction) and re-run.", flush=True)


def run_track_probe(env, u, dt):
    action_scale = u.cfg.action_scale
    n_samples = u._gait_ref_table.shape[0]
    cyc = float(u.cfg.gait_cycle_time_s)
    u.cfg.imitation_term_err_threshold = 1e9  # never early-terminate on ref deviation

    # label each column of u._leg_dof_idx / u._gait_ref_table BY NAME, not by assumed position --
    # find_joints() defaults to preserve_order=False so the real order is articulation order, not
    # LEG_JOINT_NAMES literal order.
    leg_names = [u.robot.joint_names[i] for i in u._leg_dof_idx]
    joint_labels = [NAME_TO_LABEL[n] for n in leg_names]
    knee_idx = [i for i, lbl in enumerate(joint_labels) if lbl.endswith("_knee")]
    print(f"[probe-B] joint column order (by name lookup): {joint_labels}", flush=True)

    def ref_at(phase_val: float) -> torch.Tensor:
        idx = phase_val * n_samples
        i0 = int(idx) % n_samples
        i1 = (i0 + 1) % n_samples
        frac = idx - int(idx)
        return u._gait_ref_table[i0] * (1.0 - frac) + u._gait_ref_table[i1] * frac  # (12,)

    warmup_steps = round(args_cli.warmup_cycles * cyc / dt)
    measure_steps = round(args_cli.measure_cycles * cyc / dt)
    steps_per_cycle = round(cyc / dt)
    total_steps = warmup_steps + measure_steps

    print(f"[probe-B] kd={args_cli.kd:.4f}  theoretical ceiling = effort_limit/kd = "
          f"{EFFORT_LIMIT / args_cli.kd:.2f} rad/s  "
          f"({warmup_steps} warmup + {measure_steps} measured steps, {steps_per_cycle}/cycle)",
          flush=True)

    log_q, log_ref, log_qdot, log_tau = [], [], [], []
    phase = 0.0
    with torch.inference_mode():
        for step in range(total_steps):
            phase = (phase + dt / cyc) % 1.0
            u._commands[:, 0] = 0.15  # reasserted every step, not just once
            ref = ref_at(phase)
            act = (ref / action_scale).unsqueeze(0).repeat(u.num_envs, 1)
            env.step(act)
            if step >= warmup_steps:
                log_q.append(u.robot.data.joint_pos[0, u._leg_dof_idx].clone())
                log_ref.append(ref.clone())
                log_qdot.append(u.robot.data.joint_vel[0, u._leg_dof_idx].clone())
                log_tau.append(u.robot.data.applied_torque[0, u._leg_dof_idx].clone())

    Q = torch.stack(log_q)        # (measure_steps, 12)
    REF = torch.stack(log_ref)    # (measure_steps, 12)
    QDOT = torch.stack(log_qdot)  # (measure_steps, 12)
    TAU = torch.stack(log_tau)    # (measure_steps, 12)

    # p2p(ref) from the FULL table (more accurate than the measured slice), p2p(realized) from
    # what was actually achieved.
    ref_table_p2p = u._gait_ref_table.max(dim=0).values - u._gait_ref_table.min(dim=0).values
    q_p2p = Q.max(dim=0).values - Q.min(dim=0).values
    amp_ratio = q_p2p / ref_table_p2p

    peak_qdot = QDOT.abs().max(dim=0).values
    rms_err = torch.sqrt(torch.mean((Q - REF) ** 2, dim=0))
    sat_duty = (TAU.abs() >= TORQUE_SAT_THRESHOLD).float().mean(dim=0)

    # phase lag: compare peak location of realized vs ref within the LAST measured cycle only.
    last_cyc = slice(measure_steps - steps_per_cycle, measure_steps)
    lag_ms = torch.zeros(12)
    for j in range(12):
        ref_peak_i = torch.argmax(REF[last_cyc, j]).item()
        q_peak_i = torch.argmax(Q[last_cyc, j]).item()
        lag_ms[j] = (q_peak_i - ref_peak_i) * dt * 1000.0

    ceiling = EFFORT_LIMIT / args_cli.kd
    print("\n[probe-B] ===== SUMMARY (kd={:.4f}, ceiling={:.2f} rad/s) =====".format(
        args_cli.kd, ceiling), flush=True)
    print(f"{'joint':<14}{'amp_ratio':>10}{'peak|qdot|':>12}{'ceiling':>10}"
          f"{'rms_err':>10}{'lag_ms':>9}{'sat_duty':>10}", flush=True)
    for j, name in enumerate(joint_labels):
        flag = " <-- KNEE" if j in knee_idx else ""
        print(f"{name:<14}{amp_ratio[j].item():>10.3f}{peak_qdot[j].item():>12.2f}"
              f"{ceiling:>10.2f}{rms_err[j].item():>10.4f}{lag_ms[j].item():>9.1f}"
              f"{sat_duty[j].item():>10.3f}{flag}", flush=True)

    knee_amp = min(amp_ratio[i].item() for i in knee_idx)
    knee_qdot = max(peak_qdot[i].item() for i in knee_idx)
    knee_rms = max(rms_err[i].item() for i in knee_idx)
    knee_lag = max(abs(lag_ms[i].item()) for i in knee_idx)
    print(f"\n[probe-B] KNEE (worst of L/R): amp_ratio={knee_amp:.3f}  peak|qdot|={knee_qdot:.2f} "
          f"rad/s  rms_err={knee_rms:.4f} rad  |lag|={knee_lag:.1f} ms", flush=True)
    # spike-vs-sustained sanity check: single-step numerical glitches (backlash catch-up, contact
    # transient) would show as an isolated outlier; genuine tracking shows a broad excursion.
    for i in knee_idx:
        q95 = torch.quantile(QDOT[:, i].abs(), 0.95).item()
        print(f"[probe-B]   {joint_labels[i]}: peak|qdot|={peak_qdot[i].item():.2f}  "
              f"p95|qdot|={q95:.2f}  (peak>>p95 would flag a single-step spike, not sustained speed)",
              flush=True)
    print("[probe-B] Check against HANDOFF.md pass thresholds by hand:", flush=True)
    print("[probe-B]   kd=0.05 (control): EXPECT FAIL -- knee peak|qdot| ~3.6, amp_ratio <= ~0.75."
          " If this PASSES instead, STOP -- the root-cause theory is wrong.", flush=True)
    print("[probe-B]   kd=0.017 (fix):   PASS = knee amp_ratio>=0.85, peak|qdot|>=5.4, "
          "rms_err<=0.1, lag<=40ms; hip/ankle amp_ratio>=0.9", flush=True)
    print("[probe-B]   kd=0.0221 (DR worst): PASS = knee amp_ratio>=0.80", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
