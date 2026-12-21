"""Convert two snapshots per card to a calibrated active-chain timeline.

The engine writes one pair of 32-bit timestamps per operation on its first
participating queue. Only slots rewritten between samples are considered.
"""
import argparse
import collections
import csv
import json
import math
import re
import statistics
from pathlib import Path

MASK = 2**32-1


def snapshot(path):
    ops = {}
    host = set()
    with path.open(newline="") as f:
        for end, module, seg, index, name, lane, start, stop in csv.reader(f):
            host.add(int(end))
            key = int(module), int(seg), int(index)
            if key in ops:
                raise ValueError(f"duplicate {key}")
            ops[key] = (name, int(lane), int(start), int(stop))
    if len(host) != 1:
        raise ValueError(f"invalid host anchor {path}")
    return host.pop(), ops


def pair(first, symbols):
    t1, old = snapshot(first)
    t2, new = snapshot(first.with_name(first.name.replace("_s5.", "_s8.")))
    changed = [k for k in new if k in old and new[k] != old[k]]
    if not changed or t2 <= t1:
        raise ValueError(f"no comparable replays in {first}")
    deltas = []
    rows = []
    origin = new[changed[0]][2]
    for key in changed:
        name, lane, start, stop = new[key]
        if (name, lane) != old[key][:2] or (start == stop == 0):
            raise ValueError(f"invalid sample {key}")
        delta = (stop-old[key][3]) & MASK
        if not delta:
            raise ValueError(f"stale sample {key}")
        deltas.append((t2-t1)/delta)
        offset = ((start-origin+2**31) & MASK)-2**31
        duration = (stop-start) & MASK
        if duration > 2**30:
            raise ValueError(f"invalid interval {key}")
        engine = name[:3]
        label = symbols[key[0], name] if engine == "TPC" else name
        rows.append([key[1], key[2], engine, lane, label, offset, duration, start, stop])
    lo = min(r[5] for r in rows)
    for r in rows:
        r[5] -= lo
    return sorted(rows, key=lambda x: x[5]), statistics.median(deltas), t2-t1


def coverage(rows):
    """Disjoint tick totals. Unmarked spans can include communication."""
    events = collections.defaultdict(collections.Counter)
    bounds = {}
    for segment, _, engine, _, _, start, length, *_ in rows:
        end = start + length
        if engine not in ("TPC", "MME") or length < 0:
            raise ValueError(f"unexpected interval {engine} {length}")
        events[start][engine] += 1
        events[end][engine] -= 1
        lo, hi = bounds.get(segment, (start, end))
        bounds[segment] = min(lo, start), max(hi, end)
    for lo, hi in bounds.values():
        events[lo]["segment"] += 1
        events[hi]["segment"] -= 1
    live = collections.Counter()
    totals = dict(tpc=0, mme=0, both=0, inside=0, between=0)
    prev = min(events)
    for tick in sorted(events):
        if live["TPC"]:
            label = "both" if live["MME"] else "tpc"
        elif live["MME"]:
            label = "mme"
        else:
            label = "inside" if live["segment"] else "between"
        totals[label] += tick - prev
        live.update(events[tick])
        prev = tick
    return totals


def host_spans(first):
    """Match the host step by its exact snapshot anchor, never by file order."""
    end, _ = snapshot(first.with_name(first.name.replace("_s5.", "_s8.")))
    batch = int(re.search(r"device_b(\d+)", first.name)[1])
    matches = []
    for path in first.parent.glob(f"*_b{batch}_r*_s8_*.csv"):
        with path.open(newline="") as f:
            events = list(csv.DictReader(f))
        if not events or events[0]["name"] != "step" or int(events[0]["end_ns"]) != end:
            continue
        root = events[0]
        start = int(root["start_ns"])
        if int(root["b"]) or len(events)-1 != int(root["c"]) or start >= end:
            raise ValueError(f"incomplete host capture {path}")
        result = []
        for i, e in enumerate(events):
            lo, hi = int(e["start_ns"]), int(e["end_ns"])
            parent = int(e["parent"])
            if int(e["id"]) != i-1 or not start <= lo <= hi <= end:
                raise ValueError(f"invalid host interval {path}")
            if i and not -1 <= parent < i-1:
                raise ValueError(f"invalid host parent {path}")
            if i and not (result[parent+1][2] <= lo-start <= hi-start <= result[parent+1][3]):
                raise ValueError(f"host interval outside parent {path}")
            result.append([e["name"], parent, lo-start, hi-start, int(e["layer"])])
        matches.append(result)
    if len(matches) > 1:
        raise ValueError(f"ambiguous host anchor {first}")
    return matches[0] if matches else []


def source_map(data, root):
    """Resolve observed names only. Source lines are candidates, never PC samples."""
    result = {}
    for key in sorted({row[4] for view in data.values() for row in view["rows"]}):
        if not re.fullmatch(r"[a-zA-Z0-9_]+", key):
            continue
        stem = {"banz_packed_gu": "banz_prmoe_f8mac_gu_swiglu_fp8"}.get(key, key)
        path, marker = f"kernels/src/{stem}.c", r"\bvoid\s+main\s*\("
        if key.startswith("MME_"):
            path, marker = "engine/src/native_mme_desc.cpp", r"NativeMmeCompileResult compile_mme_impl\("
        elif key == "native_rank_sum4":
            path, marker = "engine/include/banz/native_tpc.hpp", r"Program compile_rank_sum\("
        elif key == "native_down":
            path, marker = "engine/include/banz/native_tpc_projection.hpp", r"Program compile_routed_fp8_sum\("
        if not (root/path).is_file():
            continue
        lines = (root/path).read_text(encoding="utf8").splitlines()
        pos = next((i for i, line in enumerate(lines) if re.search(marker, line)), None)
        if pos is None:
            continue
        result[key] = [path, pos+1, lines[pos:pos+9]]
    return result


def firmware_matches(log, manifest):
    vendor = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        vendor[name] = digest
    files = []
    with log.open(errors="replace") as f:
        for line in f:
            if line.startswith("FW_FILE "):
                item = json.loads(line[8:])
                if item["accessed"]:
                    name, digest = item["name"], item["sha256"]
                    files.append([name, digest, vendor.get(name) == digest])
    return files


def controller_events(folder, module):
    """Associate SPMU reports with a physical module via the run's device map."""
    wrapper = folder/"wrapper.log"
    if not wrapper.exists():
        return []
    devices = set(re.findall(rf"\bmid{module}=accel(\d+)/", wrapper.read_text(errors="replace")))
    if len(devices) != 1:
        return []
    reports = []
    for path in sorted(folder.glob(f"*_accel{devices.pop()}_*_spmu.res")):
        raw = path.read_text()
        blocks = re.split(r"=+ hbm(\d+_mc\d+)_cs_spmu SPMU result +=+", raw)
        counters = {}
        for ident, block in zip(blocks[1::2], blocks[2::2]):
            if ident in counters or not re.search(r"Overflow flag\s*:\s*0\b", block):
                raise ValueError(f"duplicate or unreliable HBM report {path}")
            values = re.findall(r"([\d,]+)\s*:\s*\[(\d+)\]", block)
            counters[ident] = {int(k): int(n.replace(",", "")) for n, k in values}
            if len(values) != 6 or set(counters[ident]) != {27, 28, 52, 72, 75, 76}:
                raise ValueError(f"unexpected HBM counter selection {path}")
        if set(counters) != {f"{h}_mc{m}" for h in range(6) for m in range(2)}:
            raise ValueError(f"incomplete HBM controller coverage {path}")
        reports.append([path.name, *[sum(v[k] for v in counters.values())
                                      for k in (76, 75, 27, 28, 52, 72)]])
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--vendor-manifest", type=Path)
    parser.add_argument("--expected-segments", type=int,
                        help="Require this many distinct replay segments in every view")
    args = parser.parse_args()
    data = {}
    for first in sorted(args.folder.glob("*/device_b*_s5.ticks")):
        symbols = {}
        with (first.parent/"symbols.csv").open(newline="") as f:
            for _, module, addr, name in csv.reader(f):
                symbols[int(module), addr] = Path(name).stem
        batch, module = map(int, re.findall(r"\d+", first.name)[:2])
        key = f"{first.parent.name.split('_')[0]} B{batch} card {module}"
        rows, scale, gap = pair(first, symbols)
        segments = len({r[0] for r in rows})
        if args.expected_segments is not None and segments != args.expected_segments:
            raise ValueError(f"{key} active segment count {segments}, expected {args.expected_segments}")
        span = max(r[5]+r[6] for r in rows)
        tick_gcd = math.gcd(*(r[6] for r in rows))
        totals = collections.Counter()
        counts = collections.Counter()
        for r in rows:
            totals[r[4]] += r[6]
            counts[r[4]] += 1
        if key in data or not 19.5 < scale < 20.5 or span*scale > gap:
            raise ValueError(f"verify tick scale for {key} {scale}")
        totals_ticks = coverage(rows)
        if sum(totals_ticks.values()) != span:
            raise ValueError(f"incomplete coverage for {key}")
        ms = {name: round(ticks*scale/1e6, 4) for name, ticks in totals_ticks.items()}
        data[key] = dict(rows=rows, span=span, scale=scale, gap=gap, gcd=tick_gcd, ms=ms,
                         host=host_spans(first))
        if args.vendor_manifest:
            data[key]["firmware"] = firmware_matches(first.parent/"test.log", args.vendor_manifest)
        data[key]["hbm"] = controller_events(first.parent, module)
        print(key, "full step ms", ms)
        print(key, len(rows), segments, round(scale,5), tick_gcd,
              round(span*scale/1e6,4), [(n,counts[n],round(t*scale/1e6,3))
                                       for n,t in totals.most_common(4)])
    if not data:
        raise ValueError("missing snapshots")
    payload = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
    sources = source_map(data, args.source_root) if args.source_root else {}
    print("Mapped operations", sum(r[4] in sources for v in data.values() for r in v["rows"]),
          "of", sum(len(v["rows"]) for v in data.values()))
    page = PAGE.replace("SOURCE_HERE", json.dumps(sources).replace("<", r"\u003c"))
    args.output.write_text(page.replace("DATA_HERE", payload, 1), encoding="utf8")


PAGE = """<!doctype html><meta charset=utf-8><title>Gaudi 2 | Device operations</title>
<style>
body{background:#101624;color:#e4ebf7;font:15px system-ui;margin:3%}h1{font-size:24px}
p{max-width:100ch;color:#c0cce1}button,select,input{padding:9px;color:white;background:#273452;border:1px solid #47587a;border-radius:6px;margin:3px}
canvas{width:100%;display:block;cursor:crosshair;margin:16px 0}#info{color:#ff98c9;height:2.6em}
table{font:14px monospace;width:100%;text-align:right;border-collapse:collapse}td,th{padding:5px;border-bottom:1px solid #30415b}
td:first-child,th:first-child{text-align:left}tr:hover{background:#384968}b{color:white}
</style><h1>Gaudi 2 / Device operations</h1>
<p>One participating queue per operation. Pink = TPC. Blue = MME. Markers add barriers. Queues overlap, so their durations cannot be added to predict savings. GLM uses synthetic decode. Each card has its own clock origin.</p>
<select id="pick"></select><input id="query" placeholder="Kernel name or shape"><button id="reset">Full step</button><button id="save">Export all CSV</button>
<p id="stats"></p><p id="coverage"></p>
<details id="hbm"><summary>Physical HBM controller events | 12 controllers</summary>
<p>Separate hardware capture windows, unaligned with this decode step. ACT counts row activations. Warm physical bytes and bandwidth remain unknown.</p>
<table><thead><tr><th>Report</th><th>Read ACT</th><th>Write ACT</th><th>Read stalls</th><th>Write stalls</th><th>No read credits</th><th>Max latency level</th></tr></thead><tbody id="counters"></tbody></table></details>
<details id="fw"><summary id="fwlabel"></summary>
<p>Directory reads during the whole run. These identify files, not firmware instructions or time spent executing them.</p>
<pre id="fwlist" style="overflow:auto"></pre></details>
<details><summary id="hostlabel">Host calls</summary>
<p>Host offsets start at step entry. Device offsets start at the first observed operation. A host wait includes device work. These durations overlap.</p>
<table><thead><tr><th>Host call</th><th>Layer</th><th>Parent</th><th>Start ns</th><th>Duration ns</th></tr></thead><tbody id="host"></tbody></table>
</details><canvas id="chart"></canvas><div id="info"></div>
<section id="src" hidden><strong id="where"></strong>
<pre style="overflow:auto"><mark id="line" style="background:#fc4599;color:#111"></mark><span id="context"></span></pre>
Candidate source from the selected checkout. Timing proves the operation ran. Individual source lines were not sampled.</section>
<p>Hover for raw ticks. Click a kernel to filter. Click a bar or operation to zoom. The first table groups matching operations by kernel and merges overlapping intervals of the same kernel. Time shared across different kernels is still counted in each group.</p>
<table><thead><tr><th>Kernel or MME shape</th><th>Calls</th><th>Median µs</th><th>Peak µs</th><th>Covered ms</th></tr></thead><tbody id="groups"></tbody></table>
<p>Longest 100 matching operations. Times in ns are estimates from the median ratio of host elapsed ns to device tick change between samples 5 and 8. Raw ticks are preserved.</p>
<table><thead><tr><th>Kernel or MME shape</th><th>Queue</th><th>Segment</th><th>Op</th><th>Start µs</th><th>Ticks</th><th>Est. ns</th></tr></thead><tbody id="list"></tbody></table>
<script>
const data=DATA_HERE, el=id=>document.getElementById(id),pick=el('pick'),plot=el('chart'),ctx=plot.getContext('2d');
const sources=SOURCE_HERE;
function highlight(key){
 const s=sources[key];el('src').hidden=!key||!Object.keys(sources).length;
 el('where').textContent=key+' | '+(s?s[0]+':'+s[1]:'No source mapping');
 el('line').textContent=s?s[2][0]:'';
 el('context').textContent=s?'\\n'+s[2].slice(1).join('\\n'):'';
}
for(let k of Object.keys(data).sort((a,b)=>b[0].localeCompare(a[0])||a.localeCompare(b,'en',{numeric:true})))pick.add(new Option(k,k));
let d,left,right,hits;
function reset(){
 el('query').value='';d=data[pick.value];left=0;right=d.span;
 const files=d.firmware||[];
 el('hbm').hidden=!d.hbm.length;el('counters').replaceChildren();
 for(const record of d.hbm){
   const tr=el('counters').insertRow();
   for(const val of record)tr.insertCell().textContent=val.toLocaleString('en-US');
 }
 el('fw').hidden=!files.length;
 el('fwlabel').textContent=files.filter(f=>f[2]).length+' of '+files.length+' firmware reads match vendor SHA-256';
 el('fwlist').textContent=files.map(([name,hash,ok])=>(ok?'Match ':'No vendor match ')+name+'  '+hash).join('\\n');
 highlight('');
 el('hostlabel').textContent=d.host.length?'Host step '+(d.host[0][3]/1e6).toFixed(4)+' ms | '+(d.host.length-1)+' calls':'No matching host snapshot';
 el('host').replaceChildren();
 for(let [i,[name,parent,start,end,layer]] of d.host.entries()){
  let tr=el('host').insertRow();
  for(let v of [(i-1)+' '+name,layer<0?'':layer,parent,start,end-start])tr.insertCell().textContent=v;
 }
 draw()
}
function draw(){
 const c=d.ms;
 el('coverage').textContent='Full trace (ms) | TPC only '+c.tpc+' | MME only '+c.mme+
  ' | Both '+c.both+' | Unmarked within segments '+c.inside+' | Between segments '+c.between+
  ' | Unmarked time can include collectives and work on other queues.';
 let w=plot.width=plot.clientWidth,q=el('query').value.toLowerCase(),name=e=>e[2]+e[3];
 let lanes=[...new Set(d.rows.map(name))].sort((a,b)=>a.localeCompare(b,'en',{numeric:true}));
 plot.height=30+lanes.length*21;ctx.font='12px monospace';let x=t=>70+(t-left)*(w-75)/(right-left);hits=[];
 ctx.fillStyle='#c1cce2';lanes.forEach((n,i)=>ctx.fillText(n,0,37+i*21));
 for(let i=0;i<5;i++){let t=left+(right-left)*i/5;ctx.fillText((t*d.scale/1e6).toFixed(4)+' ms',x(t),13)}
 for(let e of d.rows){
 let t=e[5],u=t+e[6];if(t>=right||u<=left||!e[4].toLowerCase().includes(q))continue;
 let y=24+21*lanes.indexOf(name(e)),a=Math.max(70,x(t)),b=Math.max(a+1,Math.min(w,x(u)));
 ctx.fillStyle=e[2]=='TPC'?'#ee519b':'#7cb5ff';ctx.fillRect(a,y,b-a,17);hits.push([a,b,y,e]);
 if(b-a>8*e[4].length+6){ctx.fillStyle='#071225';ctx.fillText(e[4],a+3,y+13)}
 }
 el('stats').textContent=hits.length+' of '+d.rows.length+' operations | '+((right-left)*d.scale/1e6).toFixed(4)+' ms window | '+d.scale.toFixed(4)+' ns/tick estimated | duration GCD '+d.gcd+' ticks';
 const groups=new Map();
 for(let [,,,e] of hits){
  if(!groups.has(e[4]))groups.set(e[4],{dur:[],total:0,last:left});
  let g=groups.get(e[4]),end=Math.min(e[5]+e[6],right);
  g.dur.push(e[6]);g.total+=Math.max(0,end-Math.max(g.last,e[5]));g.last=Math.max(g.last,end)
 }
 el('groups').replaceChildren();
 for(let [kernel,g] of [...groups].sort((a,b)=>b[1].total-a[1].total).slice(0,10)){
  let tr=el('groups').insertRow(),n=g.dur.length;g.dur.sort((a,b)=>a-b);
  let med=(g.dur[Math.floor(n/2)]+g.dur[Math.floor((n-1)/2)])/2;
  for(let v of [kernel,n,(med*d.scale/1000).toFixed(2),(g.dur[n-1]*d.scale/1000).toFixed(2),(g.total*d.scale/1e6).toFixed(3)])tr.insertCell().textContent=v;
  tr.onclick=()=>{el('query').value=kernel;highlight(kernel);draw()}
 }
 el('list').replaceChildren();
 for(let e of hits.map(h=>h[3]).sort((a,b)=>b[6]-a[6]).slice(0,100)){
 let tr=el('list').insertRow();for(let v of [e[4],name(e),e[0],e[1],(e[5]*d.scale/1000).toFixed(2),e[6],Math.round(e[6]*d.scale)])tr.insertCell().textContent=v;tr.onclick=()=>zoom(e)
 }
}
function hit(ev){return hits.findLast(([a,b,y])=>a<=ev.offsetX&&b>=ev.offsetX&&y<=ev.offsetY&&y+17>=ev.offsetY)?.[3]}
function zoom(e){if(e&&e[6]){highlight(e[4]);left=Math.max(0,e[5]-e[6]);right=Math.min(d.span,e[5]+2*e[6]);draw()}}
plot.onmousemove=ev=>{let e=hit(ev);el('info').textContent=e?e[4]+' | '+e[2]+e[3]+' | '+e[7]+' to '+e[8]+' ticks | ~'+Math.round(e[6]*d.scale)+' ns':''};
plot.onclick=ev=>zoom(hit(ev));pick.onchange=el('reset').onclick=reset;
el('query').oninput=()=>{highlight(sources[el('query').value]?el('query').value:'');draw()};window.onresize=draw;
el('save').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([['segment,index,engine,lane,name,offset_ticks,duration_ticks,raw_start,raw_end,estimated_ns',...d.rows.map(e=>[...e,Math.round(e[6]*d.scale)].join(','))].join('\\n')]));a.download=pick.value+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};reset()
</script>"""
if __name__ == "__main__":
    main()
