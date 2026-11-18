#!/usr/bin/env python3
"""Add a policy ON/OFF control surface to t10_walk_app's main.py. Idempotent, additive.

    python3 patch_ctl.py [path/to/main.py]     (default: the board's path)

What it adds
  GET  /ctl        big ON / OFF page for the operator (Space bar = OFF)
  GET  /api/ctl    one JSON blob for both the page and plen_ctl.py (host-local state only -- no RPC)
  POST /api/on     ?auto=<seconds>  start the policy; auto-off after N s (0 = never, max 600)
  POST /api/off    stop the policy (same path as /api/stop, but records who/why)
What it changes in existing behaviour
  1. The "default_pos must be zero" guard now only refuses bundles that READ joint state. A Track 3
     bundle has no joint observation, and rad_to_deci_deg() is absolute (default_deg + rad), so a
     non-zero home pose is commanded correctly. Bundles with joint obs and a non-zero home still refuse.
  2. start_walking() still parks at zero (that is where the MCU parked on enable, so no jump), then the
     control loop RAMPS to the bundle's home pose over 1 s before the policy takes over. Without this
     the first policy step asks a robot at 0 deg for a 19 deg splay in 10 ms.
  3. Controller.stop() remembers the last reason; run() honours an auto-off deadline.
Every anchor must match exactly once or nothing is written.
"""
import sys

P = sys.argv[1] if len(sys.argv) > 1 else "/home/arduino/ArduinoApps/t10_walk_app/python/main.py"
MARK = "PLEN_CTL_PATCH_v1"

EDITS = []


def edit(old, new):
    EDITS.append((old, new))


# 1. guard
edit('''        if float(self.np.abs(self.ctrl.default_pos).max()) > 1e-6:
''', '''        if (float(self.np.abs(self.ctrl.default_pos).max()) > 1e-6          # PLEN_CTL_PATCH_v1
                and any(str(n).startswith("joint_") for n in self.ctrl.obs_names)):
''')

# 2. ramp armed at start
edit('''            self.cmd = [0.0, 0.0, 0.0]
            self._saw_outputs = False
            self.running = True
            return True, ""
''', '''            self.cmd = [0.0, 0.0, 0.0]
            self._saw_outputs = False
            self._ramp_left = 100 if float(self.np.abs(self.ctrl.default_pos).max()) > 1e-6 else 0
            self.running = True
            return True, ""
''')

# 3. remember stop reason
edit('''    def stop(self, reason: str = "") -> None:
        with self._lock:
            self.running = False
''', '''    def stop(self, reason: str = "") -> None:
        with self._lock:
            if self.running:
                self.last_stop = (time.time(), reason or "stop")
            self.running = False
            self.auto_off_at = None
''')

# 4. auto-off in the loop
edit('''            if self.running:
                try:
                    self._step(np)
''', '''            _ao = getattr(self, "auto_off_at", None)
            if self.running and _ao is not None and time.time() >= _ao:
                self.stop("auto-off timer")
            if self.running:
                try:
                    self._step(np)
''')

# 5. ramp inside _step, before the policy
edit('''        sensors = self.io.read_sensors()
        # One append per policy step while armed''', '''        _rl = getattr(self, "_ramp_left", 0)
        if _rl > 0:
            _a = 1.0 - (_rl - 1) / 100.0
            self.io.write_joint_commands(self.ctrl.default_pos * _a)
            self._ramp_left = _rl - 1
            self.steps += 1
            return
        sensors = self.io.read_sensors()
        # One append per policy step while armed''')

# 6. GET routes
edit('''        elif path == "/api/state":
            self._json(self._state())
''', '''        elif path == "/ctl":
            body = CTL_PAGE.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/ctl":
            import math as _m
            c = self.ctrl
            f = self.source.latest
            g = c.io._grav if c.io else [0.0, 0.0, -1.0]
            tilt = _m.degrees(_m.acos(max(-1.0, min(1.0, -float(g[2])))))
            ao = getattr(c, "auto_off_at", None)
            ls = getattr(c, "last_stop", None)
            self._json({
                "ready": c.ready, "running": c.running, "err": c.err, "blockers": c.blockers(),
                "outputs": bool(f.bit(1)) if f else False,
                "watchdog_trips": int(f.raw[F_WDTRIPS]) if f and len(f.raw) > F_WDTRIPS else 0,
                "cmd_gaps_over_wd": int(f.raw[F_GAPSOVERWD]) if f and len(f.raw) > F_GAPSOVERWD else 0,
                "max_cmd_gap_ms": int(f.raw[F_MAXGAP]) if f and len(f.raw) > F_MAXGAP else 0,
                "raw_len": len(f.raw) if f else 0,
                "push_hz": self.source.stats()["push_hz"],
                "frame_age_ms": c.io.frame_age_ms if c.io else 999.0,
                "steps": c.steps, "overruns": c.overruns, "step_ms": c.step_ms,
                "ramping": getattr(c, "_ramp_left", 0) > 0,
                "tilt_deg": round(tilt, 1),
                "auto_off_left_s": None if ao is None else max(0.0, round(ao - time.time(), 1)),
                "last_stop": None if ls is None else {"age_s": round(time.time() - ls[0], 1), "reason": ls[1]},
                "home_deg": [round(float(x) * 57.29578, 1) for x in c.ctrl.default_pos] if c.ctrl else None,
                "bundle": CHAMPION_DIR,
            })
        elif path == "/api/state":
            self._json(self._state())
''')

# 7. POST routes
edit('''            if u.path == "/api/start":
''', '''            if u.path == "/api/on":
                ok, msg = self.ctrl.start_walking()
                if ok:
                    a = max(0.0, min(600.0, float(q.get("auto", ["0"])[0])))
                    self.ctrl.auto_off_at = (time.time() + a) if a > 0 else None
                self._json({"ok": True} if ok else {"ok": False, "error": msg}, 200 if ok else 409)
            elif u.path == "/api/off":
                self.ctrl.stop(q.get("why", ["OFF"])[0][:60])
                self._json({"ok": True})
            elif u.path == "/api/start":
''')

CTL_PAGE = r'''
# ---- PLEN_CTL_PATCH_v1: page ---------------------------------------------------------------
CTL_PAGE = r"""<!doctype html>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PLEN 策略開關</title>
<style>
  :root { color-scheme: light dark; }
  body { font: 15px/1.5 system-ui, sans-serif; margin: 0; padding: 14px; max-width: 640px; }
  h1 { font-size: 18px; margin: 0 0 10px; }
  #big { font-size: 28px; font-weight: 800; padding: 14px; border-radius: 10px; text-align: center; }
  .on { background: #1a7f37; color: #fff; } .off { background: #666; color: #fff; }
  .bad { background: #b00; color: #fff; }
  button { font: inherit; padding: 14px 20px; border-radius: 10px; margin: 8px 8px 8px 0; }
  #off { background: #b00; color: #fff; font-weight: 800; font-size: 22px; padding: 22px 34px; }
  table { border-collapse: collapse; width: 100%; margin-top: 8px; }
  td { border-bottom: 1px solid #8884; padding: 4px 6px; } td:last-child { text-align: right; }
  #blk { color: #b00; margin-top: 8px; }
</style>
<h1>PLEN 策略開關（Track 3 站立）</h1>
<div id="big" class="off">…</div>
<div>
  <button id="off" onclick="off()">OFF（空白鍵）</button>
  <button onclick="on()">ON</button>
  自動關斷 <input id="auto" type="number" value="30" min="0" max="600" style="width:64px"> 秒（0＝不關）
</div>
<div id="blk"></div>
<table id="t"></table>
<script>
async function post(p){ const r=await fetch(p,{method:'POST'}); return r.json(); }
async function off(){ await post('/api/off?why=UI-OFF'); poll(); }
async function on(){
  if(!confirm('雙腳是否已八字張開？手在旁邊準備接？')) return;
  const j=await post('/api/on?auto='+(document.getElementById('auto').value||0));
  if(!j.ok) alert(j.error); poll();
}
document.addEventListener('keydown',e=>{ if(e.code==='Space'){e.preventDefault();off();} });
function row(k,v){ return `<tr><td>${k}</td><td>${v}</td></tr>`; }
async function poll(){
  let j; try{ j=await (await fetch('/api/ctl')).json(); }catch(e){ big('連線中斷','bad'); return; }
  if(j.running && !j.outputs && !j.ramping) big('跑著但舵機沒出力（OE 關）','bad');
  else if(j.running) big(j.ramping?'ON（歸位中）':'ON','on'); else big('OFF','off');
  document.getElementById('blk').textContent=(j.blockers||[]).join('；')||j.err;
  document.getElementById('t').innerHTML=
    row('outputs（OE 線）',j.outputs)+row('傾角',j.tilt_deg+'°（直立約 8–10）')+
    row('自動關斷剩',j.auto_off_left_s==null?'—':j.auto_off_left_s+' s')+
    row('看門狗跳脫 / 超時空檔',j.watchdog_trips+' / '+j.cmd_gaps_over_wd)+
    row('最大命令空檔',j.max_cmd_gap_ms+' ms')+row('步數 / overruns',j.steps+' / '+j.overruns)+
    row('感測幀 Hz / 幀齡',j.push_hz+' / '+j.frame_age_ms+' ms')+
    row('上次停止',j.last_stop?j.last_stop.reason+'（'+j.last_stop.age_s+' s 前）':'—')+
    row('待機姿態 (deg)',j.home_deg?j.home_deg.join(', '):'—');
}
function big(t,c){ const b=document.getElementById('big'); b.textContent=t; b.className=c; }
setInterval(poll,500); poll();
</script>
"""
'''

s = open(P).read()
if MARK in s:
    print("already patched")
    sys.exit(0)
for old, _ in EDITS:
    n = s.count(old)
    if n != 1:
        print(f"ABORT: anchor found {n} times, expected 1:\n{old[:100]}")
        sys.exit(1)
for old, new in EDITS:
    s = s.replace(old, new, 1)
anchor = "\nPAGE = r\"\"\"<!doctype html>"
if s.count(anchor) != 1:
    print("ABORT: PAGE anchor")
    sys.exit(1)
s = s.replace(anchor, CTL_PAGE + anchor, 1)
compile(s, P, "exec")
open(P, "w").write(s)
print(f"patched {P} ({len(EDITS)} edits + page)")
