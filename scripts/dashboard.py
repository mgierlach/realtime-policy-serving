"""Live health dashboard: serves a page that polls the robot's health JSONL (stdlib only).

usage: python scripts/dashboard.py --health runs/health.jsonl --port 8765   ->  http://127.0.0.1:8765
"""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>rtserve health</title>
<style>
body{font:14px system-ui,sans-serif;margin:24px;color:#191919;background:#fff}
h1{font-size:18px;font-weight:600;margin:0 0 4px} .sub{color:#666;margin-bottom:16px}
.tiles{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:20px}
.tile{border:1px solid #e5e5e5;border-radius:8px;padding:10px 14px;min-width:130px}
.tile .k{color:#666;font-size:12px} .tile .v{font-size:22px;font-weight:600;font-variant-numeric:tabular-nums}
.bad .v{color:#b42318} svg text{font-size:11px;fill:#666}
.legend{display:flex;gap:16px;color:#191919;font-size:12px;margin:4px 0}
.sw{display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px}
</style></head><body>
<h1>Robot ↔ policy health</h1><div class="sub" id="sub">waiting for data…</div>
<div class="tiles" id="tiles"></div>
<div class="legend"><span><span class="sw" style="background:#257de0"></span>action age p50 (ms)</span>
<span><span class="sw" style="background:#e5484d"></span>round trip p99 (ms)</span></div>
<svg id="chart" width="720" height="220"></svg>
<script>
const TILES=[["connected","link",v=>v?"up":"DOWN",v=>!v],["late_p99_ms","tick lateness p99",v=>v.toFixed(1)+" ms",v=>v>33],
["overruns","overruns",v=>v,v=>v>0],["frame_age_p50_ms","frame age p50",v=>v.toFixed(0)+" ms",v=>v>100],
["action_age_p50_ms","action age p50",v=>v.toFixed(0)+" ms",v=>v>300],["rtt_p99_ms","round trip p99",v=>v.toFixed(0)+" ms",v=>v>300],
["held_frac","ticks holding",v=>(100*v).toFixed(0)+"%",v=>v>0.2],["watchdog_ticks","watchdog ticks",v=>v,v=>v>0]];
function line(pts,key,color,x,y){return `<polyline fill="none" stroke="${color}" stroke-width="2" points="${
 pts.map((p,i)=>x(i)+","+y(p[key]||0)).join(" ")}"/>`}
async function tick(){
 const rows=await (await fetch("/health.json")).json(); if(!rows.length) return;
 const h=rows[rows.length-1];
 document.getElementById("sub").textContent=`${rows.length} episodes · last update ${new Date(h.t*1000).toLocaleTimeString()}`;
 document.getElementById("tiles").innerHTML=TILES.map(([k,l,f,bad])=>
  `<div class="tile ${bad(h[k])?"bad":""}"><div class="k">${l}</div><div class="v">${f(h[k])}</div></div>`).join("");
 const W=720,H=220,P=36, max=Math.max(50,...rows.flatMap(r=>[r.action_age_p50_ms||0,r.rtt_p99_ms||0]))*1.1;
 const x=i=>P+(W-P-8)*(rows.length>1?i/(rows.length-1):0.5), y=v=>H-24-(H-40)*v/max;
 let g=`<line x1="${P}" y1="${H-24}" x2="${W-8}" y2="${H-24}" stroke="#d4d4d4"/>`;
 for(const v of [0,max/2,max]) g+=`<text x="0" y="${y(v)+4}">${v.toFixed(0)}</text>`;
 g+=`<text x="${P}" y="${H-6}">episode 1</text><text x="${W-80}" y="${H-6}">episode ${rows.length}</text>`;
 g+=line(rows,"action_age_p50_ms","#257de0",x,y)+line(rows,"rtt_p99_ms","#e5484d",x,y);
 document.getElementById("chart").innerHTML=g;
}
tick(); setInterval(tick,1000);
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--health", default="runs/health.jsonl")
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    path = Path(a.health)

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health.json":
                rows = [json.loads(x) for x in path.read_text().splitlines()[-200:]] if path.exists() else []
                body, ctype = json.dumps(rows).encode(), "application/json"
            else:
                body, ctype = PAGE.encode(), "text/html; charset=utf-8"
            self.send_response(200); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"dashboard on http://127.0.0.1:{a.port} reading {path}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
