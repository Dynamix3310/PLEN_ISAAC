# plen_track3_wide19 — the ±19° splayed-stance policy, ready for the board

    checkpoint  logs/rsl_rl/plen_teacher/2026-09-08_00-03-38_wide19/model_2499.pt
    task        PLEN-Track3-Stand-Wide19-v0   (PlenTrack3StandWide19EnvCfg)
    obs 40   action 16   policy_dt 10 ms   decimation 10
    GUI-verified champion, 2026-09-08. Supersedes plen_track3_nopot as the thing to fly.

`scripts/track2_verify_deploy_bundle.py` passes all 10 checks on this directory, and
the ONNX matches the PyTorch policy to 4.8e-7 max abs diff over 512 frames. That proves
the bundle is SELF-CONSISTENT. It does not prove the policy stands on hardware.

## THE ONE THING THAT IS DIFFERENT FROM EVERY PREVIOUS BUNDLE

**The home pose is not zero any more.** This policy was trained standing with its feet
splayed ±19°, and it expects to START there:

    r_hip_r_thigh   -19.000 deg      l_hip_l_thigh   +19.000 deg
    r_ankle_r_foot  -19.000 deg      l_ankle_l_foot  +19.000 deg
    everything else   0.000 deg

The signs are OPPOSITE per leg because the hip rolls are PARALLEL in this URDF -- the
same sign moves both feet the same way, so splaying needs opposite signs. Each ankle
roll equals its own hip roll, which is what keeps that sole flat on the ground.

`deploy_contract.json` carries this as `default_ctrl_joint_pos` and `pi5_run.py` reads
it from there, so nothing needs editing by hand. But if the robot is homed to the old
flat-footed zero pose and then handed to this policy, it starts 19° away from where it
believes it is, in the two joints that matter most for lateral balance. **Confirm the
feet are visibly splayed before letting go.**

## Push it to the board

The bundle path is an env override, so the existing script needs no edit:

    cd /home/dynamix/ws/PLEN_ISAAC/.claude/worktrees/track2
    PLEN_T3_BUNDLE=$PWD/deploy/plen_track3_wide19 ./deploy/track3_push_to_board.sh push

    ./deploy/track3_push_to_board.sh which       # which bundle is live right now
    ./deploy/track3_push_to_board.sh rollback    # back to the Track 2 champion

Board is 192.168.0.173, API on :7091, app `t10_walk_app`.
The bundle must land in `~/ArduinoApps/<app>/python/` -- the app's container sees
`/home/app` as `~`, so anything scp'd to `/home/arduino` is INVISIBLE to it. The script
already handles this; do not hand-copy.

## Pre-flight, in order. Every one of these has bitten this project before.

1. **Cold boot: start the app EXACTLY ONCE.** If the router misses the MCU's one-time
   method registration in `setup()`, every CALL returns `method not available (2)` while
   the frames look perfectly normal. The only fix is `app stop` / `app start` so the MCU
   re-runs setup. Repeated reflashing makes it worse. `docker restart` does not help and
   neither does `gpioset` 37/70.
2. **Verify the firmware actually took**: `/api/state` must report `raw_len == 68`.
   Compare the decoder patch by md5 -- do NOT count `LV_INVALID` (it reads 8, not 5).
3. **Check push mode is on**: `/api/prof` -> `push_enabled`. After a cold boot it can be
   off, and the symptom is the frame rate quietly dropping to 11 Hz while `/api/state`
   looks fine. Fix with `/api/mode?m=push`.
4. **Set `ovs=0` for Track 3.** Oversampling the potentiometers is what causes the
   tremor; 0 drops it 3.5x. This bundle does not read the pots at all. **Set `ovs=1`
   again before rolling back to the Track 2 champion, which does read them.**
5. **Check the left foot IMU is alive.** It fails intermittently and `reinit` reports
   `imu:true` while still being dead. Accept it only if the two feet report DIFFERENT
   values, |a| is about 9.8, and the stationary gyro is under 0.5.
6. **Servo rail check.** If all ten tapped potentiometers read 0-6 counts, the 5 V rail
   is dead -- that is not ten broken pots. Compare a wired mux channel against an
   unconnected one; wired reading LOWER than an open pin means the rail is out.

## Judging the run — the only metric that has not lied

**Hands-off timing only, and `outputs` (the OE line) must be True for the whole run.**
This project has been fooled three times: twice by tilt statistics that were measuring
the operator's hand, and once by a 60-second timer that ran while the servos had already
gone limp and the robot was propped up by friction. `running` is not enough.

Real-robot reference, valid hands-off trials, nobody touching it:

    0.40  1.41  1.59  1.91  2.77  4.41  7.09  9.43  10.02      median 2.77 s

## What to honestly expect

In simulation this policy is the best thing this project has produced:

    hands-off fall rate     0.8 %   (wide21 2.0 %, w19long 1.9 %)
    median time-to-fall    15.35 s
    light-push survival    97.4 %   and 91.9 % for the backward direction alone
    skating                0.5 % of loaded time, 1.0 mm/s   (massfix was 46.7 %, 47 mm/s)
    catch step             67.2 % of survivors step in the band where standing firm is
                           not enough; median 9.9 mm, chained up to 6 steps
    hip-roll torque        0.00 saturated -- there is no torque wall here

**But it lands late and that gap is not fixable in the reward.** Measured in sim:

    time from impulse to foot plant   230 ms
    budget                            125 ms   (91 servo + 34 transport)

and the REAL robot's measured latency is 160 ms against that same 125 ms budget, worse
than what the sim was told to model. So the catch step you can see in the GUI is the
thing most likely NOT to survive the trip to hardware. Sim standing 15 s against the
robot's 2.77 s median is the gap; wide19 is better than wide21 IN SIMULATION and that
is a different claim from the sim2real gap having closed.

## Wiring trap

The real robot is wired right leg CH0-5, left leg CH6-11. Getting this backwards does
not raise an error anywhere -- the robot simply moves wrongly. `pi5_run.py` owns this
mapping; it is unchanged from the bundle that was already flown, so it is not new risk,
but it is the first thing to suspect if the legs act swapped.

## Files

    policy_fp32.onnx      the network, fp32 (the bridge wants fp32, not fp16)
    deploy_ref.npz        the Track 3 contract, binary form -- pi5_run.py reads this
    deploy_contract.json  the same contract, human readable. Read this one when debugging.
    pi5_run.py            the runner. Identical to plen_track3_nopot's copy.
    obs_sample.npy        256 real observation frames from sim, for offline parity checks
    act_sample.npy        the actions the policy produced for them

Filenames are deliberate: the board's `main.py` and sketch expect exactly these, so the
board needs no change to fly a new policy. Do not rename them.
