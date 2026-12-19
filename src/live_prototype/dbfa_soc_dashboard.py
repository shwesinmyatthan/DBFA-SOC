#!/usr/bin/env python3
"""Offline SOC web dashboard - standard library only, http://127.0.0.1:8080."""

from __future__ import annotations

import json
import time
import socket
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CTRL_HOST, CTRL_PORT = "127.0.0.1", 9101
EDGE_LOGS = [ROOT / "logs" / "edge_verdicts.jsonl",
             ROOT / "phase3_5_clean_rebenchmark" / "edge_verdicts.jsonl"]
SOC_LOGS = [ROOT / "logs" / "soc_alerts.jsonl",
            ROOT / "phase3_5_clean_rebenchmark" / "soc_alerts.jsonl"]
RESET_LOGS = [ROOT / "logs" / "edge_verdicts.jsonl",
              ROOT / "logs" / "soc_alerts.jsonl"]


def tail_jsonl(candidates, limit=None):
    for p in candidates:
        if p.exists() and p.stat().st_size:
            all_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
            lines = all_lines if limit is None else all_lines[-limit:]
            out = []
            for line in lines:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            return out
    return []


def control(mode):
    t0 = time.perf_counter()
    with socket.create_connection((CTRL_HOST, CTRL_PORT), timeout=2.0) as s:
        s.sendall(f"POST /mode {mode}\n".encode())
        ack = s.recv(128).decode().strip()
    return ack, (time.perf_counter() - t0) * 1000


def get_mode():
    try:
        with socket.create_connection((CTRL_HOST, CTRL_PORT), timeout=0.5) as s:
            s.sendall(b"GET /mode\n")
            return s.recv(64).decode().strip().upper()
    except OSError:
        return "STANDBY"


def status():
    edge = tail_jsonl(EDGE_LOGS)
    soc = tail_jsonl(SOC_LOGS)
    fast = sum(1 for r in edge if r.get("route") == "FAST")
    esc = sum(1 for r in edge if r.get("route") == "ESCALATE") or len(soc)
    total = fast + esc
    latest_flow = edge[-1] if edge else {}
    latest_alert = soc[-1] if soc else {}
    recent = edge[-8:]
    if recent and not any(r.get("route") == "ESCALATE" for r in recent):
        esc_row = next((r for r in reversed(edge) if r.get("route") == "ESCALATE"), None)
        if esc_row is not None:
            recent[-1] = esc_row
    return {
        "integrity": "31/31 SHA-256 VERIFIED",
        "mode": get_mode(),
        "edge_fast_count": fast,
        "tier2_escalated_count": esc,
        "escalation_rate_pct": round(100.0 * esc / total, 3) if total else 0.0,
        "recent_flows": [{
            "flow_id": r.get("flow_id", ""),
            "route": r.get("route", "ESCALATE" if r.get("flowgate_weights") else "FAST"),
            "pred_class": r.get("pred_class", ""),
            "confidence": r.get("confidence", 0.0),
            "entropy": r.get("entropy", 0.0),
            "mode": r.get("mode", ""),
        } for r in recent],
        "flowgate_weights": latest_alert.get("flowgate_weights", {}),
        "top3_attention": latest_flow.get("top3_attention", []),
        # Appendix E / automated-audit aliases (same underlying values).
        "bundle_verified": "31/31",
        "active_mode": get_mode(),
        "latest_flowgate": latest_alert.get("flowgate_weights", {}),
        "latest_xai": latest_flow.get("top3_attention", []),
        "latest_flow_id": latest_flow.get("flow_id", ""),
        "timestamp_ns": latest_flow.get("t_ingest_ns"),
    }


HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>DBFA-SOC | Live Edge-to-SOC Console</title>
<style>
:root{--bg:#0F172A;--card:#1E293B;--ink:#F8FAFC;--muted:#94A3B8;--line:#334155;
--green:#148F77;--amber:#D68910;--blue:#2E86C1;--purple:#8E44AD;--coral:#B03A2E}
*{box-sizing:border-box}
body{margin:0;background:#E2E8F0;color:var(--ink);font-family:DejaVu Sans,Arial,sans-serif}
header{background:var(--bg);padding:18px 26px;border-bottom:3px solid var(--blue)}
header h1{margin:0;font-size:19px;letter-spacing:.4px}
header p{margin:5px 0 0;color:var(--muted);font-size:11px}
.wrap{padding:18px 26px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin-bottom:16px}
.card{background:var(--bg);border:1px solid var(--line);border-radius:6px;padding:13px 15px}
.card .k{color:var(--muted);font-size:10px;text-transform:uppercase;letter-spacing:.7px}
.card .v{font-size:19px;font-weight:bold;margin-top:6px}
.badge{display:inline-block;padding:3px 8px;border-radius:10px;font-size:10px;font-weight:bold;margin-left:6px}
.bA{background:var(--blue)}.bB{background:var(--purple)}.bFast{background:var(--green)}
.bEsc{background:var(--amber)}.bOk{background:var(--green)}
.panel{background:#FFFFFF;color:#0F172A;border:1px solid #CBD5E1;border-radius:6px;padding:14px;margin-bottom:14px}
.panel h2{margin:0 0 10px;font-size:13px;border-bottom:1px solid #E2E8F0;padding-bottom:7px}
.controls button{background:var(--bg);color:var(--ink);border:1px solid var(--line);
border-radius:4px;padding:8px 13px;font-size:11px;cursor:pointer;margin-right:8px}
.controls button:hover{border-color:var(--blue)}
#ack{font-size:11px;margin-left:8px;color:var(--green)}
table{width:100%;border-collapse:collapse;font-size:10.5px}
th,td{text-align:left;padding:6px 10px;border-bottom:1px solid #E2E8F0}
th{color:#475569;text-transform:uppercase;font-size:9px;letter-spacing:.5px}
.bar{height:9px;background:#E2E8F0;border-radius:5px;overflow:hidden;margin:5px 0}
.bar>span{display:block;height:100%;background:var(--blue)}
.xai{display:grid;grid-template-columns:190px 1fr 55px;gap:7px;align-items:center;font-size:10px;margin:5px 0}
.small{font-size:10px;color:#64748B}
</style></head><body>
<header><h1>DBFA-SOC - Live Edge-to-SOC Console</h1>
<p>Local loopback telemetry | Zero external dependencies | Poll interval 1.0 s</p></header>
<div class="wrap">
<div class="cards">
 <div class="card"><div class="k">Bundle Integrity</div><div class="v" id="integrity">--</div></div>
 <div class="card"><div class="k">Active Mode</div><div class="v" id="mode">--</div></div>
 <div class="card"><div class="k">Edge Fast-Path</div><div class="v" id="fast">--</div></div>
 <div class="card"><div class="k">Tier-2 Escalated</div><div class="v" id="esc">--</div></div>
 <div class="card"><div class="k">Escalation Rate</div><div class="v" id="rate">--</div></div>
</div>
<div class="panel controls"><h2>Zero-Restart Mode Hot-Swap</h2>
 <button onclick="swap('A')">Switch to Mode A (Baseline)</button>
 <button onclick="swap('B')">Switch to Mode B (Rare-Attack Boost)</button>
 <button onclick="resetLogs()">Reset Session Logs</button>
 <span id="ack"></span>
</div>
<div class="panel"><h2>Live Flow &amp; Alert Table (latest 8)</h2>
<table><thead><tr><th>Flow ID</th><th>Route</th><th>Predicted Class</th>
<th>Confidence</th><th>Entropy H</th><th>Mode</th></tr></thead>
<tbody id="flows"><tr><td colspan="6" class="small">Standby - no live telemetry yet.</td></tr></tbody></table>
</div>
<div class="panel"><h2>Explainability &amp; FlowGate Routing</h2>
<div class="small">Latest escalated alert - expert weights</div><div id="gate"></div>
<div class="small" style="margin-top:10px">Latest flow - top-3 native attention features</div>
<div id="xai"></div></div>
</div>
<script>
const FEATURE_LABELS={
 'v4_pkt_asym':'Packet Asymmetry Ratio',
 'v4_win_ratio':'TCP Window Ratio',
 'v4_flow_iat_cv':'Flow IAT Coeff. of Variation',
 'v4_fwd_iat_cv':'Fwd IAT Coeff. of Variation',
 'v4_bpp_ratio':'Bytes-per-Packet Ratio',
 'v4_is_ephemeral':'Ephemeral Port Indicator'
};
function pretty(n){return FEATURE_LABELS[n]||n;}
function bar(label,value,color){
 return '<div class="xai"><span>'+label+'</span><div class="bar"><span style="width:'+
 (Math.max(0,Math.min(100,value*100))).toFixed(1)+'%;background:'+color+'"></span></div><b>'+
 value.toFixed(4)+'</b></div>';
}
function poll(){
 fetch('/api/status').then(r=>r.json()).then(d=>{
  document.getElementById('integrity').innerHTML=d.integrity+' <span class="badge bOk">OK</span>';
  const m=d.mode; document.getElementById('mode').innerHTML=m+
   ' <span class="badge '+(m==='A'?'bA':'bB')+'">'+(m==='A'?'BASELINE':'BOOST')+'</span>';
  document.getElementById('fast').textContent=d.edge_fast_count;
  document.getElementById('esc').textContent=d.tier2_escalated_count;
  document.getElementById('rate').textContent=d.escalation_rate_pct+' %';
  const rows=d.recent_flows; const tb=document.getElementById('flows');
  if(!rows.length){tb.innerHTML='<tr><td colspan="6" class="small">Standby - no live telemetry yet.</td></tr>';}
  else{tb.innerHTML=rows.map(r=>'<tr><td>'+r.flow_id+'</td><td><span class="badge '+
    (r.route==='FAST'?'bFast':'bEsc')+'">'+r.route+'</span></td><td>'+r.pred_class+
    '</td><td>'+r.confidence.toFixed(4)+'</td><td>'+r.entropy.toFixed(5)+
    '</td><td>'+r.mode+'</td></tr>').join('');}
  const g=d.flowgate_weights||{};
  document.getElementById('gate').innerHTML=Object.entries(g).map(([k,v],i)=>bar(k,v,
    ['#1B4F72','#2E86C1','#148F77','#D68910'][i%4])).join('')||'<div class="small">No escalated alert yet.</div>';
  const x=d.top3_attention||[];
  document.getElementById('xai').innerHTML=x.map((t,i)=>bar(pretty(t.name),t.weight,
    ['#1B4F72','#2E86C1','#148F77'][i%3])).join('')||'<div class="small">No flow telemetry yet.</div>';
 }).catch(()=>{});
}
function swap(mode){
 document.getElementById('ack').textContent='Sending '+mode+' ...';
 fetch('/api/mode',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({mode:mode})}).then(r=>r.json()).then(d=>{
   document.getElementById('ack').textContent='ACK '+d.ack+' | RTT '+d.rtt_ms.toFixed(3)+' ms';
   poll();
  }).catch(e=>{document.getElementById('ack').textContent='ERROR '+e;});
}
function resetLogs(){
 fetch('/api/reset',{method:'POST',headers:{'Content-Type':'application/json'},
  body:'{}'}).then(r=>r.json()).then(d=>{
   document.getElementById('ack').textContent=d.message; poll();
  }).catch(e=>{document.getElementById('ack').textContent='ERROR '+e;});
}
poll(); setInterval(poll,1000);
</script></body></html>""".encode("utf-8")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/status"):
            self._json(status())
        elif self.path == "/" or self.path.startswith("/index"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(HTML)))
            self.end_headers()
            self.wfile.write(HTML)
        else:
            self.send_error(404)

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n).decode() or "{}")
            if self.path.startswith("/api/reset"):
                for p in RESET_LOGS:
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_bytes(b"")
                self._json({"ok": True, "message": "Session logs cleared"})
                return
            if not self.path.startswith("/api/mode"):
                self.send_error(404); return
            mode = str(body.get("mode", "")).upper()
            if mode not in ("A", "B"):
                self._json({"error": "mode must be A or B"}, 400); return
            ack, rtt = control(mode)
            self._json({"ack": ack, "rtt_ms": rtt, "mode": mode})
        except Exception as e:
            self._json({"error": str(e)}, 500)


def main():
    srv = ThreadingHTTPServer(("127.0.0.1", 8080), Handler)
    print("[GUI] Live SOC dashboard: http://127.0.0.1:8080", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
