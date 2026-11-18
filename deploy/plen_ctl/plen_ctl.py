#!/usr/bin/env python3
"""Command-line switch for the PLEN policy running on the UNO Q. Talks HTTP only.

    plen_ctl.py status            one-line health
    plen_ctl.py preflight         the six checks from the wide19 README, pass/fail each
    plen_ctl.py on [--auto 30] [--force]   run preflight, then start the policy; it switches itself off after N s (default 30)
    plen_ctl.py off               stop the policy
    plen_ctl.py watch [secs]      print a line per second; OFF automatically if outputs drop or tilt > limit
    plen_ctl.py policy [wide19|nopot]   show / switch the loaded policy (only while OFF)\n    plen_ctl.py ovs 0|1           potentiometer oversampling (0 for Track 3, 1 before Track 2)

Env: PLEN_HOST (default 192.168.0.173), PLEN_PORT (7091).
A trial only counts if `outputs` stayed True the whole time -- `running` does not prove the servos are driven.
"""
import json
import math
import os
import sys
import time
import urllib.request

BASE = f"http://{os.environ.get('PLEN_HOST', '192.168.0.173')}:{os.environ.get('PLEN_PORT', '7091')}"


def req(path, post=False, timeout=12):
    r = urllib.request.Request(BASE + path, method="POST" if post else "GET", data=b"" if post else None)
    with urllib.request.urlopen(r, timeout=timeout) as f:
        return json.loads(f.read())


R0 = [[0.9885218739509583, -0.00024174980353564024, 0.15107771754264832],
      [-0.00024174980353564024, 0.9999949336051941, 0.003181962063536048],
      [-0.15107771754264832, -0.003181962063536048, 0.9885167479515076]]


def phys_tilt():
    """Live physical torso tilt from the accelerometer and the ORIGINAL mount rotation (independent of the
    forward-lean bias). /api/ctl's tilt_deg is the control loop's own estimate: it is stale before the first
    policy step and always includes the bias, so it must not be used to trip a run."""
    t = req("/api/imuraw")["imu"][0][:3]
    n = math.sqrt(sum(x * x for x in t)) or 1.0
    cz = sum(R0[2][k] * t[k] / n for k in range(3))
    return math.degrees(math.acos(max(-1.0, min(1.0, cz))))


def line(j):
    return (f"running={j['running']} outputs={j['outputs']} tilt={j['tilt_deg']}° "
            f"wd_trips={j['watchdog_trips']} gaps>wd={j['cmd_gaps_over_wd']} maxgap={j['max_cmd_gap_ms']}ms "
            f"steps={j['steps']} overruns={j['overruns']} auto_off_left={j['auto_off_left_s']} "
            f"last_stop={j['last_stop']}")


def preflight():
    ok_all = True

    def chk(name, ok, detail=""):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")

    j = req("/api/ctl")
    chk("controller ready, no blockers", j["ready"] and not j["blockers"], "; ".join(j["blockers"]) or j["err"])
    chk("firmware frame has the tail fields (raw_len >= 71; README's 68 predates the Jul-Sep sketch)", j["raw_len"] >= 71, f"raw_len={j['raw_len']}")
    prof = req("/api/prof")
    chk("push mode on, ~100 Hz", prof.get("push_enabled") and j["push_hz"] > 80,
        f"push_enabled={prof.get('push_enabled')} push_hz={j['push_hz']}")
    home = j["home_deg"] or []
    pol = j.get("policy", "wide19")
    if pol == "wide19":
        chk("bundle home pose splayed +-19 (wide19)", any(abs(abs(x) - 19) < 0.5 for x in home), f"home_deg={home}")
    else:
        chk(f"bundle home pose is the mechanical zero ({pol})", all(abs(x) < 0.5 for x in home), f"home_deg={home}")
    pot = req("/api/pot", post=True)
    chk("potentiometer scan off (ovs=0) for Track 3", pot["oversample"] == 0, f"ovs={pot['oversample']}")
    imu = req("/api/imuraw")["imu"]
    for name, v in zip(("torso", "l_foot", "r_foot"), imu):
        a = math.sqrt(sum(x * x for x in v[:3]))
        w = math.sqrt(sum(x * x for x in v[3:]))
        chk(f"IMU {name} alive", 7.5 < a < 12 and w < 0.5, f"|a|={a:.2f} |gyro|={w:.2f}")
    chk("left/right foot IMUs differ", imu[1] != imu[2])
    # Physical-uprightness check. /api/ctl's tilt_deg only updates while the policy runs, so use the live
    # torso accelerometer. Use the ORIGINAL mount rotation (plen_imu_mount.json.bak_20260921_before_bias,
    # key "0") on purpose: the board's current matrix carries the deliberate forward-lean bias, under which
    # a physically upright robot reads as tilted. This check asks "is the robot standing upright?", not
    # "does the policy think it is upright?".
    R = [[0.9885218739509583, -0.00024174980353564024, 0.15107771754264832],
         [-0.00024174980353564024, 0.9999949336051941, 0.003181962063536048],
         [-0.15107771754264832, -0.003181962063536048, 0.9885167479515076]]
    t = imu[0][:3]
    n = math.sqrt(sum(x * x for x in t)) or 1.0
    cz = sum(R[2][k] * t[k] / n for k in range(3))
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, cz))))
    chk("physically upright (original-mount torso lean < 5 deg)", tilt < 5, f"lean={tilt:.1f}")
    print("Manual: servo 5 V rail alive (pots not all 0-6 counts), feet visibly splayed, hands ready.")
    return 0 if ok_all else 1


def main():
    a = sys.argv[1:]
    cmd = a[0] if a else "status"
    if cmd == "status":
        print(line(req("/api/ctl")))
    elif cmd == "preflight":
        return preflight()
    elif cmd == "on":
        auto = float(a[a.index("--auto") + 1]) if "--auto" in a else 30.0
        if "--force" not in a and preflight() != 0:
            print("preflight failed -> not starting (override with --force)")
            return 1
        r = req(f"/api/on?auto={auto}", post=True)
        print(r)
        print(line(req("/api/ctl")))
    elif cmd == "off":
        print(req("/api/off?why=CLI-OFF", post=True))
        print(line(req("/api/ctl")))
    elif cmd == "watch":
        secs = float(a[1]) if len(a) > 1 else 60.0
        t0 = time.time()
        bad_out = 0
        while time.time() - t0 < secs:
            j = req("/api/ctl")
            pt = phys_tilt()
            print(f"{time.time() - t0:6.1f}s  phys_tilt={pt:4.1f}  {line(j)}", flush=True)
            if j["running"] and not j["ramping"]:
                bad_out = bad_out + 1 if not j["outputs"] else 0
                if bad_out >= 2 or pt > 40:
                    print("!! outputs dropped or physical tilt > 40 -> OFF")
                    req("/api/off?why=CLI-watch-trip", post=True)
                    return 2
            elif not j["running"]:
                print("policy is not running; last_stop =", j["last_stop"])
                return 0
            time.sleep(1.0)
    elif cmd == "policy":
        if len(a) > 1:
            print(req(f"/api/policy?name={a[1]}", post=True))
        j = req("/api/ctl")
        print("policy:", j.get("policy"), "| available:", j.get("policies"))
    elif cmd == "ovs":
        print(req(f"/api/pot?ovs={int(a[1])}", post=True))
    else:
        print(__doc__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
