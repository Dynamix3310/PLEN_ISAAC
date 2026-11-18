#!/usr/bin/env python3
"""Policy selector for t10_walk_app's /ctl page. Run AFTER patch_ctl.py. Idempotent, additive.

    python3 patch_ctl_policy.py [path/to/main.py]

Adds  POST /api/policy?name=wide19|nopot  (refused while the policy is running) which re-loads the controller
from another bundle directory under python/, and a dropdown on /ctl. `GET /api/ctl` gains `policy` (labelled by
the bundle's deploy_ref.npz md5, so a mislabelled directory cannot lie) and `policies`.

  wide19 -> python/champion              the current champion (mass-corrected URDF); the boot default
  nopot  -> python/champion_track3_nopot the Track 3 champion trained on the ORIGINAL (356 g) URDF

NOTE: the torso IMU mount rotation (plen_imu_mount.json) is shared by every policy. If it carries a forward-lean
bias, the older policy inherits it.
"""
import sys

P = sys.argv[1] if len(sys.argv) > 1 else "/home/arduino/ArduinoApps/t10_walk_app/python/main.py"
MARK = "PLEN_CTL_POLICY_v1"

HELPERS = '''
# ---- PLEN_CTL_POLICY_v1 ---------------------------------------------------------------------
POLICIES = {"wide19": "champion", "nopot": "champion_track3_nopot"}      # name -> directory under python/
_POLICY_MD5 = {"cc2ad4cbecbbbbbfbea4e2b6c249330c": "wide19",
               "718273a90409717733e4b424cbd97814": "nopot",
               "764154290bb26c611116d2a5b8872cb3": "track2-champion"}


def _policy_name() -> str:
    import hashlib
    try:
        with open(os.path.join(CHAMPION_DIR, "deploy_ref.npz"), "rb") as fh:
            return _POLICY_MD5.get(hashlib.md5(fh.read()).hexdigest(), "unknown")
    except OSError:
        return "unreadable"


def _switch_policy(ctrl, name):
    """Reload the controller from another bundle. Only while stopped; on failure the old bundle is restored."""
    global CHAMPION_DIR
    if name not in POLICIES:
        return False, "name 要是 " + " / ".join(POLICIES)
    new = os.path.join(os.path.dirname(CHAMPION_DIR), POLICIES[name])
    if not os.path.exists(os.path.join(new, "deploy_ref.npz")):
        return False, f"找不到 {new}/deploy_ref.npz"
    with ctrl._lock:
        if ctrl.running:
            return False, "策略執行中，先 OFF"
        old = CHAMPION_DIR
        ctrl.ready = False
        CHAMPION_DIR = new
        if ctrl.load():
            print(f"[T10] policy switched to {name} ({new})", flush=True)
            return True, ""
        err = ctrl.err
        CHAMPION_DIR = old
        ctrl.load()
        ctrl.err = f"切換到 {name} 失敗，已還原：{err}"
        return False, ctrl.err

'''

EDITS = []


def edit(old, new):
    EDITS.append((old, new))


# 1. helpers, placed before the patch_ctl page block
edit("\n# ---- PLEN_CTL_PATCH_v1: page", HELPERS + "\n# ---- PLEN_CTL_PATCH_v1: page")
# 2. /api/ctl fields
edit('                "bundle": CHAMPION_DIR,\n',
     '                "bundle": CHAMPION_DIR,\n                "policy": _policy_name(), "policies": list(POLICIES),\n')
# 3. POST route
edit('            elif u.path == "/api/off":\n',
     '''            elif u.path == "/api/policy":
                ok, msg = _switch_policy(self.ctrl, q.get("name", [""])[0])
                self._json({"ok": True, "policy": _policy_name()} if ok else {"ok": False, "error": msg},
                           200 if ok else 409)
            elif u.path == "/api/off":
''')
# 4. page: dropdown + logic
edit('<div id="blk"></div>\n',
     '''<div>
  策略 <select id="pol" onchange="pickPolicy()"></select>
  <span id="polnote" style="opacity:.7"></span>
</div>
<div id="blk"></div>
''')
edit("function row(k,v){",
     '''let polBusy=false;
async function pickPolicy(){
  const v=document.getElementById('pol').value; polBusy=true;
  const j=await post('/api/policy?name='+v); polBusy=false;
  if(!j.ok) alert(j.error); poll();
}
function row(k,v){''')
edit("  document.getElementById('t').innerHTML=",
     '''  const sel=document.getElementById('pol');
  if(sel.options.length!==(j.policies||[]).length){
    sel.innerHTML=(j.policies||[]).map(p=>`<option value="${p}">${p}</option>`).join('');
  }
  if(!polBusy && j.policy && [...sel.options].some(o=>o.value===j.policy)) sel.value=j.policy;
  sel.disabled=j.running||polBusy;
  document.getElementById('polnote').textContent=
    j.running?'（執行中不可切換）':(j.policy==='unknown'||j.policy==='track2-champion'?'（'+j.policy+'）':'');
  document.getElementById('t').innerHTML=''')

s = open(P).read()
if MARK in s:
    print("already patched")
    sys.exit(0)
if "PLEN_CTL_PATCH_v1" not in s:
    print("ABORT: run patch_ctl.py first")
    sys.exit(1)
for old, _ in EDITS:
    n = s.count(old)
    if n != 1:
        print(f"ABORT: anchor found {n} times, expected 1:\n{old[:90]}")
        sys.exit(1)
for old, new in EDITS:
    s = s.replace(old, new, 1)
compile(s, P, "exec")
open(P, "w").write(s)
print(f"patched {P} ({len(EDITS)} edits)")
