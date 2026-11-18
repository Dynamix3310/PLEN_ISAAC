"""T13 -- lying-flat joint sweep, robot side. Compare by eye with the simulator's video.

    http://<board-ip>:7110

The motion is defined ONCE, in sweep_schedule.py (next to this file); the simulator script
`.claude/worktrees/track2/scripts/track2_supine_sweep.py` reads the same file. Each leg servo in
turn (CH0 -> CH11) runs a sine about its zero pose: 2 cycles at 3.0 s, 2 at 1.0 s, 3 at 0.6 s,
amplitude 30 deg, trimmed on whichever side would hit a T11 mechanical stop. 153.6 s for all 12.

The MCU generates each sine itself (sketch.ino, t13_sweep) at 50 Hz; this process only starts
segments at their scheduled times. The MCU owns the interlocks: the page's 200 ms poll is the
heartbeat, so closing the tab stops the robot within 1 s.

Before RUN: robot lying on its back (face up), torso supported, every leg in free air, servo
power on, ENABLE pressed.
"""

from __future__ import annotations

import inspect
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from arduino.app_utils import App, Bridge

import sweep_schedule as sched

PORT = int(os.environ.get("T13_PORT", "7110"))
N_CH = 16
COUNTDOWN_S = 3

I2C_ERR = {
    0: "",
    1: "傳輸失敗（core 回報 1；此碼在這塊板子上不可信，看掃描結果）",
    2: "位址 NACK — 0x40 沒回應：PCA9685 沒供電？SDA/SCL 接反？",
    3: "資料 NACK",
    4: "其他錯誤",
    5: "逾時 — SDA 或 SCL 被拉住？",
    6: "位址有回應但讀不到資料",
}
SWEEP_ERR = {-1: "參數錯", -2: "輸出沒開（先按 ENABLE）", -3: "關節還沒回到零點", -4: "上一段還在跑"}

_bridge_lock = threading.Lock()


def _result(rpc):
    if hasattr(rpc, "result"):
        r = rpc.result
        return r() if callable(r) else r
    return rpc


def _call(method: str, *args):
    with _bridge_lock:
        return _result(Bridge.call(method, *args))


# --------------------------------------------------------------------------------- sequencer --
_run = {
    "running": False, "phase": "idle", "label": "", "t": 0.0, "total": 0.0,
    "countdown": 0, "error": "", "chs": [], "started_at": "",
}
_abort = threading.Event()
_run_lock = threading.Lock()


def _heartbeat() -> list[int]:
    return [int(x) for x in _call("t13_heartbeat")]


def _wait_zero(timeout_s: float = 15.0) -> bool:
    """Wait until every leg channel sits at its zero pose (the MCU slews there at 60 deg/s)."""
    t_end = time.monotonic() + timeout_s
    while time.monotonic() < t_end and not _abort.is_set():
        s = _heartbeat()
        cur = s[11:11 + N_CH]
        if all(abs(cur[c["ch"]] - c["default_deg"] * 10) <= 5 for c in sched.CHANNELS):
            return True
        time.sleep(0.1)
    return False


def _sleep_until(t_abs: float) -> bool:
    while True:
        if _abort.is_set():
            return False
        dt = t_abs - time.monotonic()
        if dt <= 0:
            return True
        time.sleep(min(dt, 0.02))


def _sequence(chs: list[int] | None, amp: float, quick: bool = False) -> None:
    segs = sched.build(amp_deg=amp, channels=set(chs) if chs else None, quick=quick)
    _run.update(total=sched.total_s(segs), error="", t=0.0,
                started_at=time.strftime("%H:%M:%S"))
    try:
        s = _heartbeat()
        if not s[2]:
            raise RuntimeError("輸出沒開：先按 ENABLE")
        _run["phase"] = "homing"
        _call("t13_default_pose")
        if not _wait_zero():
            raise RuntimeError("15 秒內沒回到零點姿勢" if not _abort.is_set() else "已停止")
        _run["phase"] = "countdown"
        for k in range(COUNTDOWN_S, 0, -1):
            _run["countdown"] = k
            if not _sleep_until(time.monotonic() + 1.0):
                raise RuntimeError("已停止")
        _run["countdown"] = 0
        _run["phase"] = "sweeping"
        t0 = time.monotonic()
        _run["_t0"] = t0
        print(f"[T13] RUN start  chs={chs or 'all'} amp={amp} total={_run['total']:.1f}s", flush=True)
        for seg in segs:
            if not _sleep_until(t0 + seg["t0"]):
                raise RuntimeError("已停止")
            _run["label"] = sched.label(seg, seg["t0"])
            if seg["kind"] != "sweep":
                continue
            c = sched.CHANNELS[seg["ch"]]
            amp_pos = int(round(c["sign"] * seg["amp_pos_deg"] * 10))
            amp_neg = int(round(c["sign"] * seg["amp_neg_deg"] * 10))
            packed = int(round(seg["period"] * 1000)) * 10 + int(seg["cycles"])
            r = int(_call("t13_sweep", seg["ch"], amp_pos, amp_neg, packed))
            print(f"[T13] {_run['label']}  -> {r}", flush=True)
            if r != 1:
                raise RuntimeError(f"CH{seg['ch']} 掃蕩被拒：{SWEEP_ERR.get(r, r)}")
        _sleep_until(t0 + _run["total"])
        _run["phase"] = "done"
        _run["label"] = "完成"
        print("[T13] RUN done", flush=True)
    except Exception as exc:  # noqa: BLE001
        _run["phase"] = "aborted"
        _run["error"] = str(exc)
        print(f"[T13] RUN aborted: {exc}", flush=True)
        try:
            _call("t13_stop")
        except Exception:  # noqa: BLE001
            pass
    finally:
        _run["running"] = False


def _ticker() -> None:
    """Keeps `t` current for the page while a run is going."""
    while True:
        t0 = _run.get("_t0")
        if _run["phase"] == "sweeping" and t0 is not None:
            _run["t"] = time.monotonic() - t0
            segs = _run.get("_segs")
            if segs:
                _run["label"] = sched.label(sched.segment_at(segs, _run["t"]), _run["t"])
        time.sleep(0.05)


def _start_run(chs: list[int] | None, amp: float, quick: bool = False) -> str:
    with _run_lock:
        if _run["running"]:
            return "已經在跑"
        _abort.clear()
        _run["running"] = True
        _run["chs"] = chs or []
        _run.pop("_t0", None)
        _run["_segs"] = sched.build(amp_deg=amp, channels=set(chs) if chs else None, quick=quick)
        threading.Thread(target=_sequence, args=(chs, amp, quick), daemon=True).start()
        return ""


# ---------------------------------------------------------------------------------------- UI --
PAGE = r"""<!doctype html>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PLEN T13 Sweep</title>
<style>
body{font-family:system-ui,sans-serif;margin:16px;background:#111;color:#eee}
button{font-size:18px;padding:10px 18px;margin:4px;border-radius:8px;border:0;cursor:pointer}
.on{background:#2a7}.off{background:#555;color:#fff}.stop{background:#c33;color:#fff;font-size:22px}
.run{background:#36c;color:#fff}
#big{font-size:40px;font-family:monospace;margin:12px 0}
#lab{font-size:20px;font-family:monospace;white-space:pre}
table{border-collapse:collapse;margin-top:10px}td,th{padding:3px 10px;border-bottom:1px solid #333;font-family:monospace}
.act{background:#353}
.err{color:#f66;font-weight:bold}
</style>
<h2>PLEN T13 — 平躺逐軸掃蕩（對照模擬）</h2>
<div>機器人<b>平躺、面朝上、每隻腳懸空</b>，舵機電源開，再按 ENABLE。空白鍵 = STOP。關掉此頁 1 秒內舵機自動斷電。</div>
<div>
 <button class="on" onclick="post('/api/enable?on=1')">ENABLE</button>
 <button class="off" onclick="post('/api/enable?on=0')">DISABLE</button>
 <button class="run" onclick="run()">RUN</button>
 <button class="stop" onclick="post('/api/stop')">STOP</button>
 振幅 <input id="amp" value="30" size="3"> 度
 <label><input type=checkbox id=quick checked>快速（每顆掃一下，共 25 秒）</label>
</div>
<div style="margin-top:6px">只跑這些（不勾 = 全部 12 顆，順序 CH0→CH11）：<span id="cks"></span></div>
<div id="big">—</div>
<div id="lab"></div>
<div id="st"></div>
<table id="tb"><tr><th>CH</th><th>關節</th><th>零點</th><th>目前</th><th>偏移</th><th>可用 +/−</th></tr></table>
<script>
const CH = __CHANNELS__;
let html='';
for (const c of CH) html += `<label><input type=checkbox id=ck${c.ch}>${c.ch}</label> `;
document.getElementById('cks').innerHTML = html;
const tb = document.getElementById('tb');
for (const c of CH) {
  const r = tb.insertRow(); r.id = 'r'+c.ch;
  r.innerHTML = `<td>${c.ch}</td><td>${c.zh} ${c.joint}</td><td>${c.default_deg}</td><td id=a${c.ch}>-</td><td id=o${c.ch}>-</td><td>+${c.room_pos_deg.toFixed(0)}/−${c.room_neg_deg.toFixed(0)}</td>`;
}
async function post(u){ const r = await fetch(u,{method:'POST'}); const j = await r.json(); if (j.error) alert(j.error); }
function run(){
  const chs = CH.filter(c=>document.getElementById('ck'+c.ch).checked).map(c=>c.ch).join(',');
  post('/api/run?amp='+document.getElementById('amp').value+(chs?'&chs='+chs:'')+(document.getElementById('quick').checked?'&quick=1':''));
}
document.addEventListener('keydown', e=>{ if (e.code==='Space'){ e.preventDefault(); post('/api/stop'); }});
async function poll(){
  try{
    const s = await (await fetch('/api/state')).json();
    if (s.error){ document.getElementById('st').innerHTML = '<span class=err>'+s.error+'</span>'; return; }
    const R = s.run;
    let big = R.phase;
    if (R.phase==='countdown') big = '倒數 '+R.countdown;
    else if (R.phase==='sweeping') big = 't = '+R.t.toFixed(2)+' / '+R.total.toFixed(1)+' s';
    document.getElementById('big').textContent = big;
    document.getElementById('lab').textContent = R.label || '';
    document.getElementById('st').innerHTML =
      `PCA9685 ${s.init?'OK':'<span class=err>init 失敗 '+s.errText+'</span>'} ｜ 輸出 ${s.enabled?'<b style="color:#4f4">ON</b>':'OFF'}`+
      (s.watchdog?' ｜ <span class=err>看門狗跳了（頁面曾斷線）</span>':'')+
      (R.error?' ｜ <span class=err>'+R.error+'</span>':'');
    for (const c of CH){
      const a = s.actual[c.ch]/10, off = c.sign*(a-c.default_deg);
      document.getElementById('a'+c.ch).textContent = a.toFixed(1);
      document.getElementById('o'+c.ch).textContent = (off>=0?'+':'')+off.toFixed(1);
      document.getElementById('r'+c.ch).className = (s.sweep && s.sweepCh===c.ch)?'act':'';
    }
  }catch(e){ document.getElementById('st').innerHTML = '<span class=err>連不上板子</span>'; }
}
setInterval(poll, 200); poll();
</script>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # noqa: A003
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        path = urlparse(self.path).path
        if path == "/":
            body = PAGE.replace("__CHANNELS__", json.dumps(sched.CHANNELS, ensure_ascii=False)).encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif path == "/api/state":
            try:
                s = _heartbeat()
            except Exception as exc:  # noqa: BLE001
                self._json({"error": f"{type(exc).__name__}: {exc}"})
                return
            self._json({
                "init": bool(s[0]), "mode1": s[1], "enabled": bool(s[2]), "watchdog": bool(s[3]),
                "err": s[4], "errText": I2C_ERR.get(s[4], f"code {s[4]}"), "tries": s[5],
                "probe": s[6], "sweep": bool(s[7]), "sweepCh": s[8], "sweepMs": s[9],
                "sweepsDone": s[10], "actual": s[11:11 + N_CH],
                "run": {k: v for k, v in _run.items() if not k.startswith("_")},
            })
        elif path == "/api/schedule":
            self._json({"channels": sched.CHANNELS, "segments": sched.build()})
        else:
            self._json({"error": "not found"}, 404)

    def do_POST(self):  # noqa: N802
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/run":
                chs = [int(x) for x in q["chs"][0].split(",") if x != ""] if "chs" in q else None
                amp = float(q.get("amp", ["30"])[0])
                if not 1.0 <= amp <= 30.0:
                    self._json({"error": "振幅要在 1–30 度"}, 400)
                    return
                if chs and any(c not in range(12) for c in chs):
                    self._json({"error": "CH 要在 0–11"}, 400)
                    return
                err = _start_run(chs, amp, q.get("quick", ["0"])[0] == "1")
                self._json({"error": err} if err else {"ok": True})
            elif u.path == "/api/stop":
                _abort.set()
                self._json({"r": int(_call("t13_stop"))})
            elif u.path == "/api/enable":
                on = int(q.get("on", ["0"])[0])
                if not on:
                    _abort.set()
                self._json({"enabled": int(_call("t13_enable", on))})
            elif u.path == "/api/scan":
                self._json({"found": [int(a) for a in _call("t13_scan")]})
            else:
                self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            self._json({"error": f"{type(exc).__name__}: {exc}"}, 500)


def _wait_for_mcu() -> bool:
    print("[T13] waiting for MCU registration...", flush=True)
    for i in range(200):
        try:
            s = _heartbeat()
        except Exception as exc:  # noqa: BLE001
            if i == 0:
                print(f"[T13] first call raised: {exc!r}", flush=True)
            time.sleep(0.02)
            continue
        print(f"[T13] MCU alive. PCA9685 init={'ok' if s[0] else 'FAILED'}", flush=True)
        return True
    print("[T13] MCU never answered. Sketch not running, or BRIDGE_BAUD != arduino-router's "
          "--serial-baudrate. If every call says 'method not available', app stop / app start once.",
          flush=True)
    return False


def serve() -> None:
    if not _wait_for_mcu():
        return
    threading.Thread(target=_ticker, daemon=True).start()
    srv = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    segs = sched.build()
    print(f"[T13] UI on http://<board-ip>:{PORT}/  ({len(segs)} segments, "
          f"{sched.total_s(segs):.1f} s for all 12)", flush=True)
    srv.serve_forever()


_started = False


def loop_once() -> None:
    global _started
    if not _started:
        _started = True
        threading.Thread(target=serve, daemon=True).start()
    time.sleep(1.0)


def _start() -> None:
    params = inspect.signature(App.run).parameters
    if "user_loop" in params:
        App.run(user_loop=loop_once)
    elif "user_thread" in params:
        App.run(user_thread=serve)
    else:
        serve()


_start()
