#!/usr/bin/env python3
"""Track 4 (2026-11-17): reproduce the ROBOT VIDEO's condition in sim -- the policy running while the
robot hangs from a hand-held strap.

`PXL_20261116_132351706.mp4` (17 s, the 2026-11-16 on-robot run) shows the robot held from above by
a strap for the whole clip: the body yaws ~90 deg back and forth around the strap every 1.5-3 s,
leans 20-30 deg, and touches the mat with a toe or a sole edge. The operator's verdict was "the sim
is clean, the robot is chaos". Before that is read as a sim-vs-robot gap, the sim has to be put in
the same situation: this probe runs the same policy with a rope from a fixed "hand" to the top of
the torso that carries a chosen fraction of the body weight, and scores how regular the gait stays.

Blocks (one process, identical policy / command / start phase):
  none      free-standing, the condition every sim number so far was taken in
  f = 0.0   rope just taut, no load at rest (a pure safety tether)
  f = 0.3 / 0.6 / 0.9   rope pre-tensioned to carry that fraction of the weight at the standing pose

The rope is unilateral (pulls only), acts on a point `--attach_z` above the floor at the standing
pose, transmits no yaw torque, and is re-anchored above the robot at every reset.

  python -u scripts/t4_strap_probe.py --headless --device cuda --checkpoint <ckpt> --slew 0.1
"""
import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--task", default="PLEN-Track4-Walk-StudentFT-v0")
parser.add_argument("--per_group", type=int, default=64)
parser.add_argument("--steps", type=int, default=1500)
parser.add_argument("--slew", type=float, default=0.0)
parser.add_argument("--cmd_vx", type=float, default=0.02)
parser.add_argument("--support", type=str, default="none,0.0,0.3,0.6,0.9")
parser.add_argument("--com_x_mm", type=str, default="-6,6")
parser.add_argument("--rope_len", type=float, default=0.10)
parser.add_argument("--rope_k", type=float, default=400.0)
parser.add_argument("--rope_zeta", type=float, default=0.3)
parser.add_argument("--attach_z", type=float, default=0.22, help="attach height above the floor at the standing pose [m]")
parser.add_argument("--seed", type=int, default=5)
parser.add_argument("--video", type=str, default="", help="mp4 path: record env 0 (use --per_group 1 and ONE --support value)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.video:
    args_cli.enable_cameras = True
app = AppLauncher(args_cli).app

import importlib  # noqa: E402

import gymnasium as gym  # noqa: E402
import torch  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import PLEN_ISSAC.tasks  # noqa: F401,E402

torch.backends.cudnn.allow_tf32 = False


def main():
    torch.manual_seed(args_cli.seed)
    specs = [s.strip() for s in args_cli.support.split(",")]
    G = len(specs)
    n = args_cli.per_group
    N = G * n
    mod, cls = gym.spec(args_cli.task).kwargs["env_cfg_entry_point"].split(":")
    cfg = getattr(importlib.import_module(mod), cls)()
    cfg.scene.num_envs = N
    cfg.sim.device = args_cli.device
    cfg.seed = args_cli.seed
    cfg.push_curriculum_start = 0.0
    cfg.push_curriculum_iters = 10**9
    if args_cli.slew > 0.0:
        cfg.target_slew_rad = float(args_cli.slew)
    if args_cli.com_x_mm:
        lo, hi = (float(v) for v in args_cli.com_x_mm.split(","))
        cfg.events.com_displacement.params["com_range"]["x"] = (lo * 1e-3 / 0.431, hi * 1e-3 / 0.431)
    agent_cfg = load_cfg_from_registry(args_cli.task, "rsl_rl_cfg_entry_point")
    if args_cli.video:
        import os
        import shutil
        import tempfile

        cfg.viewer.origin_type = "env"
        cfg.viewer.eye = (0.50, -0.50, 0.38)
        cfg.viewer.lookat = (0.0, 0.0, 0.14)
        cfg.viewer.resolution = (960, 540)
        vdir = tempfile.mkdtemp(prefix="t4strap_", dir=os.path.dirname(os.path.abspath(args_cli.video)))
        genv = gym.make(args_cli.task, cfg=cfg, render_mode="rgb_array")
        genv = gym.wrappers.RecordVideo(genv, video_folder=vdir, step_trigger=lambda st: st == 0,
                                        video_length=args_cli.steps, disable_logger=True)
        env = RslRlVecEnvWrapper(genv, clip_actions=getattr(agent_cfg, "clip_actions", None))
    else:
        env = RslRlVecEnvWrapper(gym.make(args_cli.task, cfg=cfg), clip_actions=getattr(agent_cfg, "clip_actions", None))
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args_cli.device)
    runner.load(args_cli.checkpoint)
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    u = env.unwrapped
    dev = u.device
    rob = u.robot
    gid = torch.arange(N, device=dev) // n
    has_rope = torch.zeros(N, dtype=torch.bool, device=dev)
    frac = torch.zeros(N, device=dev)
    for g, s in enumerate(specs):
        if s != "none":
            has_rope[gid == g] = True
            frac[gid == g] = float(s)

    tid = rob.find_bodies("torso")[0][0]
    masses = rob.root_physx_view.get_masses().to(dev)
    weight = masses.sum(dim=1) * 9.81                                   # (N,)
    k = float(args_cli.rope_k)
    c = 2.0 * float(args_cli.rope_zeta) * math.sqrt(k * float(masses.sum(dim=1).mean()))
    L = float(args_cli.rope_len)
    stretch0 = frac * weight / k                                        # pre-stretch at the standing pose
    anchor = torch.zeros(N, 3, device=dev)
    valid = torch.zeros(N, dtype=torch.bool, device=dev)
    since = torch.zeros(N, dtype=torch.long, device=dev)
    r_local = torch.zeros(N, 3, device=dev)                             # attach point in the torso LINK frame
    state = {"r_set": False, "T_sum": torch.zeros(N, device=dev), "T_n": 0}
    zhat = torch.tensor([0.0, 0.0, 1.0], device=dev)

    cmd = torch.tensor([args_cli.cmd_vx, 0.0, 0.0], device=dev)
    orig_reset = u._reset_idx

    def reset_idx(env_ids):
        orig_reset(env_ids)
        ids = torch.arange(N, device=dev) if env_ids is None else env_ids
        u._commands[ids] = cmd
        u._stand_env[ids] = False
        u._gait_phase[ids] = 0.0            # the robot's runner boots at phase 0
        valid[ids] = False
        since[ids] = 0

    u._reset_idx = reset_idx

    orig_apply = u._apply_action

    def rope():
        d = rob.data
        p_link = d.body_link_pos_w[:, tid]
        q = d.body_link_quat_w[:, tid]
        p_com = d.body_com_pos_w[:, tid]
        v_com = d.body_com_lin_vel_w[:, tid]
        w = d.body_com_ang_vel_w[:, tid]
        if not state["r_set"] and int(since.min()) >= 2:
            # attach point: straight above the torso link origin, `attach_z` above the floor
            r_local[:, 2] = args_cli.attach_z - float((p_link[:, 2] - u.scene.env_origins[:, 2]).mean())
            state["r_set"] = True
            print(f"[STRAP] torso link z {float(p_link[:, 2].mean()):.3f} m -> attach offset +{float(r_local[0, 2]):.3f} m in the link frame", flush=True)
        r_att = quat_apply(q, r_local)
        p_att = p_link + r_att
        r_c = p_att - p_com
        v_att = v_com + torch.cross(w, r_c, dim=-1)
        need = has_rope & ~valid & (since >= 2) & state["r_set"]
        if need.any():
            anchor[need] = p_att[need] + zhat * (L + stretch0[need]).unsqueeze(-1)
            valid[need] = True
        since.add_(1)
        dvec = anchor - p_att
        dist = dvec.norm(dim=-1).clamp(min=1e-6)
        dirv = dvec / dist.unsqueeze(-1)
        stretch = dist - L
        ddist = -(v_att * dirv).sum(dim=-1)
        T = torch.clamp(k * stretch + c * ddist, min=0.0) * (stretch > 0).float() * valid.float()
        F = T.unsqueeze(-1) * dirv
        tau = torch.cross(r_c, F, dim=-1)
        rob.set_external_force_and_torque(F.unsqueeze(1).contiguous(), tau.unsqueeze(1).contiguous(),
                                          body_ids=[tid], is_global=True)
        state["T_sum"] += T
        state["T_n"] += 1

    def hooked():
        orig_apply()
        rope()

    u._apply_action = hooked

    rope_vis = None
    if args_cli.video and bool(has_rope.any()):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

        rope_vis = VisualizationMarkers(VisualizationMarkersCfg(
            prim_path="/Visuals/rope",
            markers={"dot": sim_utils.SphereCfg(
                radius=0.004, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.1, 0.1)))},
        ))

    feet = u._feet_body_ids
    feet_r = u._feet_body_ids_robot
    db = float(u.cfg.gait_swing_deadband)
    T_steps = int(round(float(u.cfg.gait_clock_period_s) / u.step_dt))

    with torch.inference_mode():
        env.reset()
        obs = env.get_observations()

    S = args_cli.steps
    footz = torch.zeros(S, N, 2, device=dev)
    yaw_cum = torch.zeros(N, device=dev)
    yaw_prev = None
    yaw_min = torch.zeros(N, device=dev)
    yaw_max = torch.zeros(N, device=dev)
    trips = torch.zeros(G, device=dev)
    tilt_s = torch.zeros(N, device=dev)
    tilt_max = torch.zeros(N, device=dev)
    match_s = torch.zeros(N, device=dev)
    slip_s = torch.zeros(N, device=dev)
    slip_n = torch.zeros(N, device=dev)
    dt_s = torch.zeros(N, device=dev)
    gyro = torch.zeros(S, N, 3, device=dev)
    fgyro = torch.zeros(S, N, device=dev)
    ss_s = torch.zeros(N, device=dev)
    prev_t = None
    lim = rob.data.soft_joint_pos_limits[:, u._ctrl_dof_idx]
    onehot = torch.nn.functional.one_hot(gid, G).float()

    for t in range(S):
        with torch.inference_mode():
            a = policy(obs)
            obs, _, dones, extras = env.step(a)
            term = u.reset_terminated.clone()
            trips += onehot.T @ term.float()
            d = rob.data
            footz[t] = d.body_link_pos_w[:, feet_r, 2]
            qw = d.root_link_quat_w
            yaw = torch.atan2(2.0 * (qw[:, 0] * qw[:, 3] + qw[:, 1] * qw[:, 2]),
                              1.0 - 2.0 * (qw[:, 2] ** 2 + qw[:, 3] ** 2))
            if yaw_prev is not None:
                dy = torch.remainder(yaw - yaw_prev + math.pi, 2.0 * math.pi) - math.pi
                dy = torch.where(term, torch.zeros_like(dy), dy)       # a reset teleports the yaw
                yaw_cum += dy
                yaw_min = torch.minimum(yaw_min, yaw_cum)
                yaw_max = torch.maximum(yaw_max, yaw_cum)
            yaw_prev = yaw
            g = d.projected_gravity_b
            tilt = torch.atan2(g[:, :2].norm(dim=-1), -g[:, 2])
            tilt_s += tilt
            tilt_max = torch.maximum(tilt_max, tilt)
            s_ph = torch.sin(2.0 * math.pi * u._gait_phase)
            swing = torch.stack((s_ph < -db, s_ph > db), dim=1)
            in_c = u.contact_sensor.data.net_forces_w[:, feet, 2] > 0.1
            match_s += (in_c == ~swing).float().mean(dim=1)
            ss_s += (in_c.float().sum(dim=1) == 1).float()
            fv = d.body_lin_vel_w[:, feet_r, :2].norm(dim=-1)
            slip_s += (fv * in_c.float()).sum(dim=1)
            slip_n += in_c.float().sum(dim=1)
            tgt = torch.clamp(u._target_joint_pos, lim[..., 0], lim[..., 1])
            if prev_t is not None:
                dt_s += (tgt - prev_t)[:, :12].abs().mean(dim=1)
            prev_t = tgt.clone()
            gyro[t] = d.root_ang_vel_b
            if rope_vis is not None and bool(valid[0]):
                p_att0 = d.body_link_pos_w[0, tid] + quat_apply(d.body_link_quat_w[0:1, tid], r_local[0:1])[0]
                w_ = torch.linspace(0.0, 1.0, 14, device=dev).unsqueeze(-1)
                rope_vis.visualize(translations=p_att0.unsqueeze(0) * (1 - w_) + anchor[0:1] * w_)
            fgyro[t] = d.body_ang_vel_w[:, feet_r].norm(dim=-1).mean(dim=1)

    # gait regularity from the foot heights, skipping the first 2 s
    z = footz[200:]                                              # (S', N, 2)
    zc = z - z.mean(dim=0, keepdim=True)
    den = (zc * zc).sum(dim=0).clamp(min=1e-12)                  # (N, 2)
    ac = (zc[:-T_steps] * zc[T_steps:]).sum(dim=0) / den         # autocorrelation at one gait period
    half = T_steps // 2
    lr = (zc[:-half, :, 0] * zc[half:, :, 1]).sum(dim=0) / torch.sqrt(den[:, 0] * den[:, 1])
    lift = (z.amax(dim=0) - z.amin(dim=0)) * 1000.0              # foot height range [mm]
    sup = state["T_sum"] / max(state["T_n"], 1) / weight
    print(f"[STRAP] task {args_cli.task}  {N} envs = {G} x {n}  {S} steps  cmd vx {args_cli.cmd_vx}  slew {args_cli.slew}  "
          f"rope L {L} m k {k:.0f} N/m c {c:.1f}  gait period {T_steps} steps", flush=True)
    hdr = (f"[STRAP] {'block':10s} {'load%':>6s} {'trips/min':>9s} {'tilt':>6s} {'tiltmax':>7s} {'yaw range':>9s} "
           f"{'|yaw rate|':>10s} {'gyro xy p99':>11s} {'foot gyro':>9s} {'period ac':>9s} {'L/R alt':>8s} {'clock ok':>8s} "
           f"{'1-foot':>7s} {'lift mm':>7s} {'slip m/s':>8s} {'|dtarget|':>9s}")
    print(hdr, flush=True)
    env_min = n * S * u.step_dt / 60.0
    for gi, s in enumerate(specs):
        m = gid == gi
        gy = gyro[200:, m]
        print(f"[STRAP] {('f=' + s) if s != 'none' else 'free':10s} {100 * float(sup[m].mean()):6.0f} "
              f"{float(trips[gi]) / env_min:9.2f} {math.degrees(float(tilt_s[m].mean()) / S):5.1f}d "
              f"{math.degrees(float(tilt_max[m].median())):6.1f}d {math.degrees(float((yaw_max - yaw_min)[m].median())):8.0f}d "
              f"{float(gy[..., 2].abs().mean()):10.2f} {float(torch.quantile(gy[..., :2].abs().flatten()[::7], 0.99)):11.2f} "
              f"{float(fgyro[200:, m].mean()):9.2f} {float(ac[m].mean()):9.2f} {float(lr[m].mean()):8.2f} "
              f"{100 * float(match_s[m].mean()) / S:7.0f}% {100 * float(ss_s[m].mean()) / S:6.0f}% "
              f"{float(lift[m].mean()):7.1f} {float((slip_s[m] / slip_n[m].clamp(min=1)).mean()):8.3f} "
              f"{float(dt_s[m].mean()) / S:9.3f}", flush=True)
    print("[STRAP] DONE", flush=True)
    env.close()
    if args_cli.video:
        import glob

        got = sorted(glob.glob(os.path.join(vdir, "*.mp4")))
        if got:
            shutil.move(got[0], args_cli.video)
            print(f"[STRAP] video -> {args_cli.video}", flush=True)
        shutil.rmtree(vdir, ignore_errors=True)


if __name__ == "__main__":
    main()
    app.close()
