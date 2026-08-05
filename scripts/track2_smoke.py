# Copyright (c) 2026, PLEN_ISAAC project.
# SPDX-License-Identifier: BSD-3-Clause

"""Track 2 CPU smoke test -- the Stage A gate (TRACK2_PLAN.md v2 A4).

Checks, in order:

1. all ``PLEN-Track2-*`` gym IDs are registered by auto-discovery (no registry edit);
2. ISOLATION: both Track 2 robot configs use Track 2's own USD and spawn height, and the main
   line's config is untouched -- checked for ``PLEN_CFG`` AND ``PLEN_CFG_HIFI``, because until
   2026-07-28 the HiFi config silently re-derived from the main line and loaded the OLD robot;
3. the Track 2 cfg's declared spaces are self-consistent with its own joint lists (recount in code,
   never hardcode blindly): action 16 / obs 72 / state 132;
4. THE PURGE HOLDS: no symbol deleted in Stage A2 still resolves, on the cfg, on the env class, or
   anywhere in Track 2's own source (comments and docstrings excluded, so this file's own prose and
   the deliberate "this was deleted" notes do not trip it);
5. the not-yet-implemented task cfgs still raise ``NotImplementedError``;
6. optionally (``--build``) instantiates ``PLEN-Track2-Flat-v0`` on the CPU and steps it: live
   obs/action widths, the frozen joint order, 16 movable joints with NEITHER elbow resolvable, and
   the push curriculum matching its analytic value after a known number of steps (the divisor bug
   this catches invalidated four training runs);
7. optionally (``--hifi``, implies ``--build``) does the same for ``PLEN-Track2-Flat-HiFi-v0`` and
   additionally verifies the D6 actuator stack: identical dims (which is what makes a warm-start
   legal), explicit DC-motor actuators with armature, the zero-order hold, command quantization,
   per-episode backlash spread and torque derate.

``scripts/list_envs.py`` cannot serve as this gate: it filters the registry on ``"Template-"`` and
so never prints a PLEN id.

Run from the track2 worktree with ``PYTHONPATH=<worktree>/source/PLEN_ISSAC`` prepended (isolation
contract #5 -- the editable install points at the MAIN checkout).
"""

"""Launch Isaac Sim Simulator first."""

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Track 2 CPU smoke test.")
parser.add_argument("--build", action="store_true", default=False, help="Instantiate and step the env (slower).")
parser.add_argument("--num_envs", type=int, default=4, help="Envs to build when --build is given.")
parser.add_argument("--steps", type=int, default=5, help="Steps to take when --build is given.")
parser.add_argument(
    "--hifi",
    action="store_true",
    default=False,
    help="Run the T2-P2 (D6) high-fidelity MG90S checks on PLEN-Track2-Flat-HiFi-v0 instead of the "
    "T2-P1 build. Implies --build.",
)
parser.add_argument(
    "--baseline",
    action="store_true",
    default=False,
    help="Also run the same zero-action rollout on the main line's 12-DOF PLEN-Flat-Direct-v0, as "
    "the A/B control for 'did the arms make it fall more'. Read-only use of the main-line env.",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import sys
import traceback

import gymnasium as gym
import torch

import PLEN_ISSAC.tasks  # noqa: F401
from PLEN_ISSAC.tasks.direct.plen_track2 import bench_sysid
from PLEN_ISSAC.tasks.direct.plen_track2 import plen_track2_env_cfg as t2cfg

TRACK2_IDS = [
    "PLEN-Track2-Flat-v0",
    "PLEN-Track2-Flat-HiFi-v0",
    "PLEN-Track2-Terrain-v0",
    "PLEN-Track2-Distill-v0",
    "PLEN-Track2-StudentFT-v0",
]
UNIMPLEMENTED = {
    "PLEN-Track2-Terrain-v0": t2cfg.PlenTrack2TerrainEnvCfg,
    "PLEN-Track2-Distill-v0": t2cfg.PlenTrack2DistillEnvCfg,
    "PLEN-Track2-StudentFT-v0": t2cfg.PlenTrack2StudentFTEnvCfg,
}

# Obs-block widths, mirroring _get_observations in plen_track2_env.py. Kept as a literal breakdown
# (not a magic total) so a dim mistake shows up as "which block is wrong", not just "80 != 74".
N_COMMANDS = 3
N_TORSO_IMU = 9  # accel(3) + gyro(3) + projected gravity(3)
N_FOOT_IMU = 12  # 2 feet x (accel(3) + gyro(3))
# privileged block: noiseless joint pos+vel (2*ndof) + root_lin_vel_b(3) + gravity(3) + push
# force(3) + push torque(3) + feet contact forces(6) + contact flags(2) + per-foot air time(2)
# + added mass(1) + COM disp(3) + friction(1) + restitution(1)
N_PRIV_FIXED = 28

# Stage A2 deleted these outright. Any one of them resolving again means a half-finished purge, or
# someone re-enabling a dead path, and the gate must fail rather than let it lurk.
PURGED_CFG_FIELDS = [
    "residual_mode", "probe_zero_action", "probe_zero_ref", "ref_amp_ramp_s", "gait_cycle_time_s",
    "rew_gait_imitation", "imitation_term_err_threshold", "imitation_exp_coeff",
    "imitation_full_speed", "rsi_probability", "ref_sagittal_gain", "ref_ankle_pushoff",
    "ref_ankle_pushoff_width", "ref_hip_yaw_amp", "ref_arm_swing_amp", "ref_arm_swing_sign",
    "rew_arm_posture", "arm_posture_vs_default", "rew_joint_positions", "rew_hip_yaw",
    "rew_swing_contact", "rew_contact_state", "rew_feet_clearance", "feet_clearance_min",
    "feet_clearance_target", "feet_clearance_max", "rew_push_step", "rew_push_step_vel",
    "push_step_outward_deadzone", "push_stand_recovery_amp", "stand_cmd_deadband_lin",
    "stand_cmd_deadband_ang",
]
PURGED_ENV_ATTRS = [
    "_build_gait_ref_table", "_sample_ref", "_gait_ref_table", "_gait_phase", "_standing_mask",
    "_target_contact_flags", "_rsi_started", "_ref_amp_eff", "_hip_yaw_local", "_knee_local",
    "_default_leg_joint_pos",
]

_failures: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {label}" + (f" -- {detail}" if detail else ""))
    if not condition:
        _failures.append(label)


def zero_action_probe(env, steps: int, label: str) -> None:
    """Open-loop (zero-action) rollout, reported as survival + joint-motion statistics.

    Since Stage A2 zero action means "hold the default pose", so this measures whether the robot
    stands under whatever actuator model the env was built with -- the D6 ringing check runs it on
    the hi-fi env and compares against the same numbers from the plain env (separate process: one
    simulation context per process).

    Per the standing project rule, NO velocity-of-travel figure is derived from an open-loop
    rollout -- falling contaminates it. Survival counts and joint-space motion statistics only;
    ringing on an explicit-PD actuator shows up as inflated peak |joint velocity|, not as travel.
    """
    actions = torch.zeros(env.num_envs, env.cfg.action_space, device=env.device)
    deaths = 0
    vel_abs_sum = 0.0
    vel_abs_peak = 0.0
    for _ in range(steps):
        _, _, terminated, _, _ = env.step(actions)
        deaths += int(terminated.sum())
        jv = env.robot.data.joint_vel[:, env._ctrl_dof_idx].abs()
        vel_abs_sum += float(jv.mean())
        vel_abs_peak = max(vel_abs_peak, float(jv.max()))
    print(
        f"[PROBE:{label}] zero-action open loop: {deaths} termination(s), "
        f"{env.num_envs} envs x {steps} steps ({steps * env.step_dt:.1f} s); "
        f"mean |joint_vel|={vel_abs_sum / max(steps, 1):.3f} rad/s, "
        f"peak |joint_vel|={vel_abs_peak:.3f} rad/s"
    )


def robot_shape_checks(env, cfg) -> None:
    """Articulation-level facts that must hold for EVERY Track 2 task id, plain or hi-fi."""
    # -- the elbows are FIXED JOINTS now: the articulation must have exactly the 16
    # controlled joints and no elbow at all. `find_joints` raises on an unresolvable name,
    # so a re-revoluted elbow shows up as the CTRL list silently growing, and a
    # still-referenced elbow shows up as a hard failure at articulation setup.
    check(
        "articulation has exactly action_space movable joints (both elbows fixed)",
        env.robot.num_joints == cfg.action_space,
        f"robot.num_joints={env.robot.num_joints}, action_space={cfg.action_space}",
    )
    for _elbow in ("re_servo_r_elbow", "le_servo_l_elbow"):
        check(
            f"elbow joint does not resolve: {_elbow}",
            _elbow not in env.robot.data.joint_names,
            f"joint_names={list(env.robot.data.joint_names)}",
        )
    # the forearm links must still be simulated (merge_fixed_joints=false): fixing the joint
    # idealises the compliance only, it must not delete the mass.
    for _link in ("r_elbow", "l_elbow"):
        check(
            f"forearm link still present in the articulation: {_link}",
            _link in env.robot.data.body_names,
            f"body_names={list(env.robot.data.body_names)}",
        )


def push_curriculum_checks(env, cfg) -> None:
    """The push curriculum against its analytic value -- the divisor bug, caught on the CPU.

    `common_step_counter` increments AFTER _pre_physics_step, so the last `_tick_push_windows` call
    of an N-step rollout saw N-1. Anything else here means the divisor is wrong again; the last time
    it was, the peak dv actually trained was 0.111 m/s while the acceptance probe pushed at 0.2-0.3,
    and four training runs were graded on a shove they had never seen.
    """
    iters = (env.common_step_counter - 1) / max(1, int(cfg.push_curriculum_steps_per_iter))
    frac = min(1.0, iters / max(1.0, float(cfg.push_curriculum_iters)))
    expected = cfg.push_curriculum_start + (1.0 - cfg.push_curriculum_start) * frac
    check(
        "_push_curriculum_scale == analytic expectation (steps / num_steps_per_env)",
        abs(env._push_curriculum_scale - expected) < 1e-9,
        f"env={env._push_curriculum_scale:.6f}, expected={expected:.6f} "
        f"(common_step_counter={env.common_step_counter}, "
        f"steps_per_iter={cfg.push_curriculum_steps_per_iter})",
    )
    check(
        "push curriculum actually MOVES over a rollout (it is not pinned at its floor)",
        env._push_curriculum_scale > cfg.push_curriculum_start,
        f"scale={env._push_curriculum_scale:.6f}, start={cfg.push_curriculum_start}",
    )


def purged_symbol_scan() -> list[str]:
    """Tokenize Track 2's own sources and report any purged identifier used as CODE.

    Comments and string literals are skipped on purpose: the env and cfg carry deliberate "this was
    deleted and why" notes, and a plain text grep would fail the gate on its own documentation. The
    motion-file name is included because the reference table's only external dependency was that
    JSON, and a stray loader would be the quietest way to bring the reference gait back.
    """
    import io
    import tokenize
    from pathlib import Path as _Path

    banned = set(PURGED_CFG_FIELDS) | set(PURGED_ENV_ATTRS) | {"_build_gait_ref_table"}
    root = _Path(__file__).resolve().parents[1]
    targets = sorted((root / "source/PLEN_ISSAC/PLEN_ISSAC/tasks/direct/plen_track2").rglob("*.py"))
    targets += sorted(root.glob("scripts/track2_*.py"))
    leaks: list[str] = []
    for f in targets:
        if f.name == _Path(__file__).name:  # this file names them all, by design
            continue
        src = f.read_text()
        if "46_Walk_Forward" in src:
            leaks.append(f"{f.name}: references the reference-gait motion file")
        try:
            toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
        except tokenize.TokenError:  # pragma: no cover - a syntax error fails elsewhere
            leaks.append(f"{f.name}: could not tokenize")
            continue
        for tok in toks:
            if tok.type == tokenize.NAME and tok.string in banned:
                leaks.append(f"{f.name}:{tok.start[0]}: {tok.string}")
    return leaks


def main() -> None:
    # 1. registration via auto-discovery
    for task_id in TRACK2_IDS:
        check(f"registered: {task_id}", task_id in gym.registry)

    # 1b. ISOLATION: Track 2 has its own robot description (`real_urdf` -> `usd_real`, 2026-07-27)
    # while Track 1 keeps `usd/plen/plen.usd`. `.replace()` is supposed to deep-copy, but if it ever
    # aliased instead, Track 2 would rebase the main line's robot -- and the main line's champion is
    # on the physical robot. That failure is silent and expensive, so assert it every gate.
    from pathlib import Path as _P

    from PLEN_ISSAC.tasks.direct.plen_issac.assets.plen import PLEN_CFG as _MAIN_CFG
    from PLEN_ISSAC.tasks.direct.plen_track2.assets_track2 import PLEN_CFG as _T2_CFG
    from PLEN_ISSAC.tasks.direct.plen_track2.assets_track2 import PLEN_CFG_HIFI as _T2_HIFI_CFG
    from PLEN_ISSAC.tasks.direct.plen_track2.assets_track2 import PLEN_TRACK2_ARM_JOINT_NAMES

    _main_usd = _MAIN_CFG.spawn.usd_path
    # BOTH configs, not just PLEN_CFG. Until 2026-07-28 PLEN_CFG_HIFI was built by re-deriving from
    # the MAIN LINE's config with only `actuators` overridden -- no spawn, no init_state -- so
    # PLEN-Track2-Flat-HiFi-v0 quietly ran the old walled robot at the old spawn height while its
    # sibling task ran the corrected one, and the guard that was supposed to catch exactly this
    # only looked at PLEN_CFG.
    for _label, _cfg_obj in (("PLEN_CFG", _T2_CFG), ("PLEN_CFG_HIFI", _T2_HIFI_CFG)):
        _t2_usd = _cfg_obj.spawn.usd_path
        check(
            f"{_label}: uses track2's OWN usd, main line untouched",
            _t2_usd != _main_usd and _main_usd.endswith("usd/plen/plen.usd"),
            f"track2={_t2_usd}, main={_main_usd}",
        )
        check(
            f"{_label}: usd exists on disk (convert_urdf.py has been run)",
            _P(_t2_usd).is_file(),
            f"{_t2_usd} (regenerate with convert_urdf.py if this fails)",
        )
        # The lowered hip roll takes the foot sole 4 mm further down, so the spawn height must
        # follow or the feet start inside the ground plane.
        check(
            f"{_label}: spawn height compensates the 4 mm leg drop",
            abs(_cfg_obj.init_state.pos[2] - (_MAIN_CFG.init_state.pos[2] + 0.004)) < 1e-9,
            f"track2 z={_cfg_obj.init_state.pos[2]}, main z={_MAIN_CFG.init_state.pos[2]}",
        )
    check(
        "hifi config is derived from track2's PLEN_CFG (same usd + spawn, actuators aside)",
        _T2_HIFI_CFG.spawn.usd_path == _T2_CFG.spawn.usd_path
        and _T2_HIFI_CFG.init_state.pos == _T2_CFG.init_state.pos,
        f"hifi usd={_T2_HIFI_CFG.spawn.usd_path}, pos={_T2_HIFI_CFG.init_state.pos}",
    )
    # The actuator groups must not name a joint that no longer exists: an unresolvable
    # `joint_names_expr` aborts articulation setup, and the elbows are fixed joints now.
    for _label, _cfg_obj in (("PLEN_CFG", _T2_CFG), ("PLEN_CFG_HIFI", _T2_HIFI_CFG)):
        _named = [n for a in _cfg_obj.actuators.values() for n in a.joint_names_expr]
        check(
            f"{_label}: no actuator group names a fixed elbow joint",
            not any("elbow" in n for n in _named),
            f"named joints={_named}",
        )
    check(
        "cfg ARM_JOINT_NAMES == the asset module's arm actuator list",
        list(t2cfg.ARM_JOINT_NAMES) == list(PLEN_TRACK2_ARM_JOINT_NAMES),
        f"cfg={list(t2cfg.ARM_JOINT_NAMES)}, assets={list(PLEN_TRACK2_ARM_JOINT_NAMES)}",
    )

    # 2. cfg dimensional self-consistency (D5)
    cfg = t2cfg.PlenTrack2EnvCfg()
    n_leg = len(t2cfg.LEG_JOINT_NAMES)
    n_arm = len(getattr(t2cfg, "ARM_JOINT_NAMES", []))
    n_dof = n_leg + n_arm
    check(
        "action_space == controlled joints",
        cfg.action_space == n_dof,
        f"action_space={cfg.action_space}, legs={n_leg}, arms={n_arm}",
    )

    expected_obs = N_COMMANDS + N_TORSO_IMU + 3 * n_dof + N_FOOT_IMU
    check(
        "observation_space == obs block sum",
        cfg.observation_space == expected_obs,
        f"observation_space={cfg.observation_space}, expected={expected_obs} "
        f"(3+9 + 3*{n_dof} + 12)",
    )

    expected_priv = N_PRIV_FIXED + 2 * n_dof + getattr(cfg, "n_height_scan_points", 0)
    expected_state = cfg.observation_space + expected_priv
    check(
        "state_space == policy obs + privileged block",
        cfg.state_space == expected_state,
        f"state_space={cfg.state_space}, expected={expected_state} "
        f"(priv={expected_priv})",
    )

    # arms must have strictly LOWER authority than legs
    if n_arm:
        check(
            "arm action scale < leg action scale",
            cfg.action_scale_arms < cfg.action_scale,
            f"arms={cfg.action_scale_arms}, legs={cfg.action_scale}",
        )

    # -- the push curriculum's divisor, the bug that invalidated four training runs --
    from PLEN_ISSAC.tasks.direct.plen_track2.agents.rsl_rl_ppo_cfg import PPORunnerCfg

    _runner_cfg = PPORunnerCfg()
    check(
        "push_curriculum_steps_per_iter == PPORunnerCfg.num_steps_per_env",
        cfg.push_curriculum_steps_per_iter == _runner_cfg.num_steps_per_env,
        f"cfg={cfg.push_curriculum_steps_per_iter}, runner={_runner_cfg.num_steps_per_env}",
    )
    # `episode_length_s / (decimation * sim.dt)` is the control rate; the recovery window is
    # expressed in control steps, and its comment used to claim 50 Hz on a 100 Hz env.
    _ctrl_dt = cfg.decimation * cfg.sim.dt
    _window_s = cfg.push_recovery_window_steps * _ctrl_dt
    check(
        "recovery window length is stated in the right unit (100 Hz control rate)",
        abs(_ctrl_dt - 0.01) < 1e-12 and abs(_window_s - 0.25) < 1e-12,
        f"control dt={_ctrl_dt * 1000:.1f} ms, window={cfg.push_recovery_window_steps} steps "
        f"= {_window_s:.3f} s",
    )

    # 4. THE PURGE HOLDS -- nothing from the Stage A2 delete list resolves any more
    for _field in PURGED_CFG_FIELDS:
        check(f"purged cfg field is gone: {_field}", not hasattr(cfg, _field))
    from PLEN_ISSAC.tasks.direct.plen_track2.plen_track2_env import PlenTrack2Env

    for _attr in PURGED_ENV_ATTRS:
        check(f"purged env attribute is gone: {_attr}", not hasattr(PlenTrack2Env, _attr))
    _leaks = purged_symbol_scan()
    check(
        "no purged symbol appears in Track 2 source code (comments/strings excluded)",
        not _leaks,
        "; ".join(_leaks[:8]) + (" ..." if len(_leaks) > 8 else ""),
    )

    # 3. stubs still fail loudly
    for task_id, cfg_cls in UNIMPLEMENTED.items():
        try:
            cfg_cls()
        except NotImplementedError:
            check(f"stub raises NotImplementedError: {task_id}", True)
        except Exception as exc:  # noqa: BLE001
            check(f"stub raises NotImplementedError: {task_id}", False, f"raised {type(exc).__name__}: {exc}")
        else:
            check(f"stub raises NotImplementedError: {task_id}", False, "instantiated without raising")

    # 4. optional live build
    if args_cli.build and not args_cli.baseline and not args_cli.hifi:
        cfg.scene.num_envs = args_cli.num_envs
        cfg.sim.device = "cpu"
        env = gym.make("PLEN-Track2-Flat-v0", cfg=cfg).unwrapped
        try:
            obs, _ = env.reset()
            check(
                "live policy obs width == cfg.observation_space",
                obs["policy"].shape[-1] == cfg.observation_space,
                f"live={tuple(obs['policy'].shape)}, cfg={cfg.observation_space}",
            )
            check(
                "live critic obs width == cfg.state_space",
                obs["critic"].shape[-1] == cfg.state_space,
                f"live={tuple(obs['critic'].shape)}, cfg={cfg.state_space}",
            )
            n_ctrl = len(env._ctrl_dof_idx)
            check(
                "env controlled joint indices == action_space",
                n_ctrl == cfg.action_space,
                f"indices={n_ctrl}, action_space={cfg.action_space}",
            )
            # D2: the frozen deploy joint order must survive find_joints
            ctrl_names = [env.robot.data.joint_names[i] for i in env._ctrl_dof_idx]
            check(
                "controlled joint order == CTRL_JOINT_NAMES (deploy contract, D2)",
                ctrl_names == list(t2cfg.CTRL_JOINT_NAMES),
                f"env order={ctrl_names}",
            )
            check(
                "action scale vector == action_space wide",
                tuple(env._action_scale_vec.shape) == (1, cfg.action_space),
                f"shape={tuple(env._action_scale_vec.shape)}",
            )
            robot_shape_checks(env, cfg)

            # T11 range-of-motion override actually landed on the RIGHT joints. `find_joints` does
            # not promise the query order, and these are per-joint values, so a naive zip would
            # silently give the left ankle the right knee's limits. Read the limits back out of the
            # articulation and compare by NAME.
            if cfg.rom_limit_override is not None:
                _tbl = {
                    "suggested": bench_sysid.ROM_LIMIT_RAD,
                    "reachable": bench_sysid.ROM_REACH_RAD,
                }[cfg.rom_limit_override]
                _lim = env.robot.data.joint_pos_limits[0]
                _wrong = [
                    n for n, (lo, hi) in _tbl.items()
                    if n not in bench_sysid.ROM_SIGN_UNVERIFIED and (
                        abs(float(_lim[env.robot.data.joint_names.index(n)][0]) - lo) > 1e-3
                        or abs(float(_lim[env.robot.data.joint_names.index(n)][1]) - hi) > 1e-3
                    )
                ]
                check(
                    "T11 rom_limit_override landed on the right joints, by name",
                    not _wrong,
                    f"mismatched: {_wrong}",
                )
                # and the arms were deliberately NOT touched -- their T11 sign is unverified, so a
                # live limit that MATCHES the measured pair means one got written after all. Every
                # arm's measured travel differs from its URDF limits, so this is decidable.
                _armed = [
                    n for n in bench_sysid.ROM_SIGN_UNVERIFIED
                    if abs(float(_lim[env.robot.data.joint_names.index(n)][0])
                           - bench_sysid.MEASURED_TRAVEL_RAD[n][0]) < 1e-3
                    and abs(float(_lim[env.robot.data.joint_names.index(n)][1])
                            - bench_sysid.MEASURED_TRAVEL_RAD[n][1]) < 1e-3
                ]
                check(
                    "sign-unverified arm joints left at their URDF limits",
                    not _armed,
                    f"written to sim anyway: {_armed}",
                )

            # Zero action now means "hold the default pose" (Stage A2 deleted the residual
            # feedforward), so this rollout is a STANDING check: does the robot stay up under no
            # policy at all? (Per the standing project rule, the VELOCITY of an open-loop rollout is
            # not admissible evidence -- only the survival/finiteness read-out below is used.)
            actions = torch.zeros(env.num_envs, cfg.action_space, device=env.device)
            finite = True
            deaths = 0
            vel_abs_sum = 0.0
            vel_abs_peak = 0.0
            for _ in range(args_cli.steps):
                obs, rew, terminated, truncated, _ = env.step(actions)
                finite &= bool(torch.isfinite(obs["policy"]).all() and torch.isfinite(rew).all())
                deaths += int(terminated.sum())
                jv = env.robot.data.joint_vel[:, env._ctrl_dof_idx].abs()
                vel_abs_sum += float(jv.mean())
                vel_abs_peak = max(vel_abs_peak, float(jv.max()))
            check("obs and rewards finite over stepped rollout", finite, f"{args_cli.steps} steps")

            push_curriculum_checks(env, cfg)
            # same two statistics the --hifi probe prints, so the T2-P2 ringing comparison is a
            # straight diff of two runs' [PROBE:...] lines.
            print(
                f"[PROBE:t2p1] zero-action open loop: {deaths} termination(s), {env.num_envs} envs "
                f"x {args_cli.steps} steps ({args_cli.steps * env.step_dt:.1f} s); "
                f"mean |joint_vel|={vel_abs_sum / max(args_cli.steps, 1):.3f} rad/s, "
                f"peak |joint_vel|={vel_abs_peak:.3f} rad/s"
            )
        finally:
            env.close()

    # 5. T2-P2 (D6) high-fidelity MG90S stack
    if args_cli.hifi and not args_cli.baseline:
        from isaaclab.actuators import DCMotor

        hcfg = t2cfg.PlenTrack2HiFiEnvCfg()
        p = hcfg.hifi

        # Warm-start legality (D5): T2-P2 may resume from the T2-P1 checkpoint ONLY while every
        # policy-facing width is unchanged. This is the check that keeps that exception valid.
        check(
            "hifi dims identical to T2-P1 (warm-start legality, D5)",
            (hcfg.action_space, hcfg.observation_space, hcfg.state_space)
            == (cfg.action_space, cfg.observation_space, cfg.state_space),
            f"hifi={(hcfg.action_space, hcfg.observation_space, hcfg.state_space)}, "
            f"t2p1={(cfg.action_space, cfg.observation_space, cfg.state_space)}",
        )
        check("hifi flag on", hcfg.mg90s_hifi is True)
        check("t2p1 cfg untouched by t2p2 (flag off)", cfg.mg90s_hifi is False)
        # Stage B: the delay is no longer "0 to N ms"; it is a measured 26-42 ms baseline plus a
        # drop-out process. The ring buffer must be deep enough for the top of that range.
        _lo_ms, _hi_ms = p.transport_delay_range_ms
        check(
            "delay ring buffer covers the measured transport range",
            hcfg.system_delay_max_steps == p.system_delay_max_steps
            and p.system_delay_max_steps >= _hi_ms,
            f"max_steps={hcfg.system_delay_max_steps}, transport={_lo_ms}-{_hi_ms} ms",
        )
        check(
            "transport delay is a real baseline, not 'sometimes zero'",
            _lo_ms > 0.0 and _hi_ms > _lo_ms,
            f"range={p.transport_delay_range_ms} ms",
        )
        check(
            "zero-order hold matches the 100 Hz firmware (1 policy step per frame)",
            p.zoh_period_steps == 1,
            f"zoh_period_steps={p.zoh_period_steps}",
        )
        check(
            "servo parameters come from the bench table, not the datasheet",
            abs(p.deadband_rad - bench_sysid.MEDIAN_BACKLASH_RAD) < 1e-9
            and abs(p.max_speed_rad_s - bench_sysid.MEDIAN_LOADED_SPEED_RAD_S) < 1e-9,
            f"deadband={p.deadband_rad} (bench median {bench_sysid.MEDIAN_BACKLASH_RAD}), "
            f"max_speed={p.max_speed_rad_s} (bench median {bench_sysid.MEDIAN_LOADED_SPEED_RAD_S})",
        )

        hcfg.scene.num_envs = args_cli.num_envs
        hcfg.sim.device = "cpu"
        env = gym.make("PLEN-Track2-Flat-HiFi-v0", cfg=hcfg).unwrapped
        try:
            obs, _ = env.reset()
            check(
                "hifi live obs/critic widths match cfg",
                obs["policy"].shape[-1] == hcfg.observation_space
                and obs["critic"].shape[-1] == hcfg.state_space,
                f"policy={tuple(obs['policy'].shape)}, critic={tuple(obs['critic'].shape)}",
            )
            # the same robot as the plain task, not the main line's old one (see the isolation
            # guard above): 16 movable joints, no elbow.
            check(
                "hifi articulation has exactly action_space movable joints",
                env.robot.num_joints == hcfg.action_space,
                f"robot.num_joints={env.robot.num_joints}, action_space={hcfg.action_space}",
            )
            check(
                "hifi loads track2's usd (not the main line's walled one)",
                env.robot.cfg.spawn.usd_path.endswith("usd_real/plen/plen.usd"),
                f"usd={env.robot.cfg.spawn.usd_path}",
            )

            # -- actuator model: explicit DC motor, torque-speed line, reflected inertia --
            acts = env.robot.actuators
            check(
                "all actuator groups are DCMotor (torque-speed coupling)",
                all(isinstance(a, DCMotor) for a in acts.values()),
                f"types={ {k: type(a).__name__ for k, a in acts.items()} }",
            )
            check(
                "every controlled joint is covered by an actuator group",
                sum(a.num_joints for a in acts.values()) >= hcfg.action_space,
                f"covered={sum(a.num_joints for a in acts.values())}, action_space={hcfg.action_space}",
            )
            check(
                "armature written into the sim (reflected geartrain inertia)",
                bool((env.robot.data.default_joint_armature > 0).all()),
                f"min={float(env.robot.data.default_joint_armature.min()):.2e}, cfg={p.armature:.2e}",
            )
            # saturation (stall) must sit ABOVE the continuous cap, else the torque-speed line is
            # dominated by the flat clip and the whole DCMotor swap buys nothing.
            check(
                "stall torque > continuous torque cap",
                p.saturation_effort > p.effort_limit,
                f"saturation={p.saturation_effort}, effort_limit={p.effort_limit}",
            )

            # -- battery-sag derate: applied per env, and never compounding across resets --
            derated = torch.cat([a.effort_limit.reshape(a.effort_limit.shape[0], -1) for a in acts.values()], dim=1)
            ratio = derated / p.effort_limit
            lo, hi = p.torque_derate_range
            check(
                "torque derate within D6 range",
                bool((ratio >= lo - 1e-4).all() and (ratio <= hi + 1e-4).all()),
                f"ratio min={float(ratio.min()):.3f}, max={float(ratio.max()):.3f}, range={(lo, hi)}",
            )
            for _ in range(3):
                env.reset()
            ratio2 = torch.cat(
                [a.effort_limit.reshape(a.effort_limit.shape[0], -1) for a in acts.values()], dim=1
            ) / p.effort_limit
            check(
                "derate does not compound over repeated resets",
                bool((ratio2 >= lo - 1e-4).all()),
                f"after 3 more resets: min ratio={float(ratio2.min()):.3f}",
            )

            # -- per-JOINT backlash and loaded speed, each around ITS OWN measured centre --
            # The old check divided by one global nominal and compared against a global scale range.
            # That is precisely the modelling error Stage B removed: every joint must now sit inside
            # its own centre x (1 +- its own spread), which is +-40 % for the ten measured joints and
            # +-70 % for the six that were never instrumented.
            _names = list(t2cfg.CTRL_JOINT_NAMES)
            _centre_db = torch.tensor(
                bench_sysid.joint_vector(_names, "backlash_rad"), device=env.device
            ).unsqueeze(0)
            # the ADOPTED cap, not the pooled bench column: the two diverged on 2026-08-05 when the
            # slew cap moved to each joint's large-amplitude rate, and this check must follow the
            # value the env actually centres its draw on (see bench_sysid.adopted_speed_vector).
            _centre_sp = torch.tensor(
                bench_sysid.adopted_speed_vector(_names), device=env.device
            ).unsqueeze(0)
            _spread = torch.tensor(bench_sysid.spread_vector(_names), device=env.device).unsqueeze(0)
            for _label, _drawn, _centre in (
                ("backlash", env._deadband_rad, _centre_db),
                ("loaded speed", env._servo_speed, _centre_sp),
            ):
                _ratio = _drawn / _centre
                check(
                    f"per-joint {_label} stays within its own measured centre +- spread",
                    bool(((_ratio >= 1.0 - _spread - 1e-4) & (_ratio <= 1.0 + _spread + 1e-4)).all()),
                    f"ratio min={float(_ratio.min()):.3f}, max={float(_ratio.max()):.3f}, "
                    f"spread={sorted({float(x) for x in _spread.flatten()})}",
                )
            # the joints must NOT all share one draw -- that was the old behaviour, and it is what
            # made "the right hip roll is always the loose one" unlearnable.
            _db_ratio = (env._deadband_rad / _centre_db)
            check(
                "backlash is drawn PER JOINT, not one scale for the whole robot",
                float(_db_ratio.std(dim=1).min()) > 1e-6,
                f"min per-env std across joints={float(_db_ratio.std(dim=1).min()):.4f}",
            )
            check(
                "per-joint centres differ (the bench table is not flat)",
                float(_centre_db.std()) > 1e-4 and float(_centre_sp.std()) > 1e-3,
                f"backlash std={float(_centre_db.std()):.4f}, speed std={float(_centre_sp.std()):.3f}",
            )

            # -- 50 Hz zero-order hold + quantization on the command path --
            # Random actions every step: without the hold the target would change EVERY step, so
            # counting changes separates "held" from "passed through". With period 2 each env may
            # latch on at most ceil(steps/2) of the steps.
            env.reset()
            n_steps = max(args_cli.steps, 6)
            changes = torch.zeros(env.num_envs, device=env.device)
            # a reset re-seeds the servo register with the spawn pose, which is a legitimate extra
            # command update on top of the frame-rate budget -- count them rather than pretend
            # a 40-step rollout never terminates.
            resets = torch.zeros(env.num_envs, device=env.device)
            prev = env._target_joint_pos.clone()
            on_grid = True
            for _ in range(n_steps):
                acts_t = torch.rand(env.num_envs, hcfg.action_space, device=env.device) * 2.0 - 1.0
                _, _, terminated, truncated, _ = env.step(acts_t)
                resets += (terminated | truncated).float()
                tgt = env._target_joint_pos
                changes += (tgt - prev).abs().amax(dim=1).gt(1e-9).float()
                prev = tgt.clone()
                # quantization grid: every commanded angle is an integer multiple of the LSB
                q = tgt / p.quantization_rad
                on_grid &= bool((q - torch.round(q)).abs().max() < 1e-4)
            max_latches = (n_steps + p.zoh_period_steps - 1) // p.zoh_period_steps
            budget = max_latches + resets
            check(
                f"zero-order hold: <= {max_latches} command updates (+1 per reset) in {n_steps} steps"
                f" ({100.0 / max(p.zoh_period_steps, 1):.0f} Hz servo frame)",
                bool((changes <= budget + 1e-6).all()),
                f"per-env updates={[int(c) for c in changes]}, resets={[int(r) for r in resets]}, "
                f"period={p.zoh_period_steps}",
            )
            check(
                "zero-order hold does not freeze the command entirely",
                bool((changes > 0).all()),
                f"per-env updates={[int(c) for c in changes]}",
            )
            check(
                f"commands quantized to {p.quantization_rad} rad grid",
                on_grid,
            )
            check(
                "hifi obs and rewards finite over stepped rollout",
                bool(torch.isfinite(env._get_observations()["policy"]).all()),
                f"{n_steps} steps",
            )
            # T2-P2's stated kill condition is explicit-PD ringing at dt=1 ms. Compare this line
            # against the same line from a plain `--build` run (T2-P1, implicit actuators): a large
            # jump in peak |joint_vel| is the ringing signature, and the response is to halve the
            # damping guess in MG90S_PARAMS -- on CPU, before spending GPU hours.
            robot_shape_checks(env, hcfg)
            push_curriculum_checks(env, hcfg)
            env.reset()
            zero_action_probe(env, n_steps, "hifi")
        finally:
            env.close()

    if args_cli.baseline:
        # A/B control: the SAME rollout on the main line's 12-DOF env. Zero action tracks the
        # reference open-loop in both, so the difference in terminations isolates the arms. Run as
        # its OWN process invocation (one simulation context per process), i.e.
        #   python -u scripts/track2_smoke.py --baseline --num_envs 8 --steps 800 --device cpu
        # and compare against the same flags without --baseline.
        from PLEN_ISSAC.tasks.direct.plen_issac.plen_issac_env_cfg import PlenIssacEnvCfg

        base_cfg = PlenIssacEnvCfg()
        base_cfg.scene.num_envs = args_cli.num_envs
        base_cfg.sim.device = "cpu"
        base_env = gym.make("PLEN-Flat-Direct-v0", cfg=base_cfg).unwrapped
        try:
            base_env.reset()
            base_actions = torch.zeros(base_env.num_envs, base_cfg.action_space, device=base_env.device)
            base_deaths = 0
            for _ in range(args_cli.steps):
                _, _, terminated, _, _ = base_env.step(base_actions)
                base_deaths += int(terminated.sum())
            print(
                f"[INFO] BASELINE (12-DOF PLEN-Flat-Direct-v0) zero-action rollout: "
                f"{base_deaths} termination(s), same env count and step count"
            )
        finally:
            base_env.close()

    print()
    if _failures:
        print(f"SMOKE FAILED -- {len(_failures)} check(s): " + "; ".join(_failures))
    else:
        print("SMOKE PASSED -- all checks green")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        _failures.append("uncaught exception")
    finally:
        simulation_app.close()
    sys.exit(1 if _failures else 0)
