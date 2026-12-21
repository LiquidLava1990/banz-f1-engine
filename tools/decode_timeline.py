"""Validate BANZ_DECODE_TRACE CSV captures and build a standalone host timeline."""
import argparse
import collections
import csv
import json
import re
from pathlib import Path


def read_trace(path):
    rows = []
    with path.open(encoding="utf8", newline="") as f:
        for line in csv.DictReader(f):
            idx, parent, layer, name, start, end, a, b, c = line.values()
            idx, parent, layer, start, end, a, b, c = map(
                int, (idx, parent, layer, start, end, a, b, c))
            if idx != len(rows)-1 or end < start or not -2 <= parent < idx:
                raise ValueError(f"{path} invalid event {idx}")
            depth = 0
            if rows:
                if parent == -2:
                    raise ValueError("extra root")
                p = rows[parent+1]
                if start < p[9] or end > p[3]:
                    raise ValueError(f"{path} overlapping children or bad parent at {idx}")
                p[9] = end
                p[5] -= end-start
                depth = p[4]+1
            elif name != "step" or b:
                raise ValueError(f"{path} missing root or dropped {b}")
            rows.append([layer, name, start, end, depth, end-start, a, b, c, start, parent])
    if not rows or rows[0][8] != len(rows)-1:
        raise ValueError(f"{path} truncated")
    for row in rows:
        del row[9]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    groups = collections.defaultdict(dict)
    for path in sorted(args.folder.rglob("*.csv")):
        match = re.fullmatch(r"(async|sync|glm)_b(\d+)_r(\d+)_s(\d+)_(\d+)", path.stem)
        if not match:
            continue
        mode, batch, rank, sample, pid = match.groups()
        label = "paired " if path.parent.name == "paired" else ""
        key = f"{label}{mode} B{batch} sample {sample}"
        if rank in groups[key]:
            raise ValueError(f"duplicate {key} rank {rank}")
        rows = read_trace(path)
        groups[key][rank] = rows
        root = rows[0]
        totals = collections.Counter()
        for row in rows:
            totals[row[1]] += row[5]
        print(key, rank, pid, len(rows)-1, root[5], root[3]-root[2], root[6], totals.most_common(4))
    if not groups:
        raise ValueError("no captures")
    for key, group in groups.items():
        if set(group) != (set("0123") if key.startswith("glm") else {"0"}):
            raise ValueError(f"incomplete ranks for {key}")
    payload = json.dumps(groups, separators=(",", ":")).replace("<", r"\u003c")
    args.output.write_text(PAGE.replace("DATA_HERE", payload), encoding="utf8")


PAGE = """<!doctype html><meta charset="utf-8"><title>Decode | Host timeline</title>
<style>
body{background:#101624;color:#edf2ff;font:15px system-ui;margin:3%}h1{font-size:24px}
p{color:#becce0;max-width:92ch}select,input,button{background:#25334a;color:white;padding:9px;border:1px solid #52627a;border-radius:6px;margin:3px}
canvas{display:block;width:100%;margin:16px 0;cursor:crosshair}table{font:14px monospace;width:100%;text-align:right;border-collapse:collapse}
td,th{padding:5px;border-bottom:1px solid #30415b}td:nth-child(3){text-align:left}tr:hover{background:#384968}
#info{color:#ff98c9;min-height:2em}b{color:white}
</style><h1>Decode / Host timeline</h1>
<p><b>Async</b> is Qwen4 batch replay. <b>Sync</b> is a serialized diagnostic. <b>Paired</b> runs compare the same prompts in both modes. <b>GLM</b> is a synthetic TP4 profile. Each view is a single forward call. Waits include device work. Unassigned step time includes overhead. No device kernel timestamps.</p>
<select id="pick"></select><input id="filter" placeholder="Filter by name or L12"><button id="reset">Full step</button><button id="save">Export CSV</button>
<p id="stats"></p><canvas id="plot"></canvas><div id="info"></div>
<p>Hover for times. Click to zoom. Pink = waits, blue = transfers, gold = reductions. Nested durations overlap. Self time excludes direct children. Table shows the 100 longest visible spans. Export includes all rows.</p>
<table><thead><tr><th>Rank</th><th>Layer</th><th>Host span</th><th>Start ns</th><th>Elapsed ns</th><th>Self ns</th><th>Args</th></tr></thead><tbody id="list"></tbody></table>
<p>Arguments for step = minimum observed clock delta in ns, drops, events. MME = M,K,N. Transfer and allreduce = bytes. Submit = packet bytes, barriers where available. Wait = target.</p>
<script>
const data=DATA_HERE, el=id=>document.getElementById(id), pick=el('pick'), plot=el('plot'), ctx=plot.getContext('2d');
for(let key of Object.keys(data).sort((a,b)=>a.localeCompare(b,'en',{numeric:true})))pick.add(new Option(key,key));
let rows,origin,left,right,hits;
function reset(){
 rows=Object.entries(data[pick.value]).flatMap(([r,events])=>events.map((e,i)=>[+r,...e,i-1]));
 origin=left=Math.min(...rows.map(e=>e[3]));right=Math.max(...rows.map(e=>e[4]));draw()
}
function draw(){
 const query=el('filter').value.toLowerCase(),w=plot.width=plot.clientWidth;
 let dy=19*(2+Math.max(...rows.map(e=>e[5]))),h=plot.height=dy*Object.keys(data[pick.value]).length+28;
 let x=t=>65+(w-70)*(t-left)/(right-left);
 ctx.font='12px monospace';hits=[];let visible=[];
 for(let i=0;i<5;i++){let t=left+(right-left)*i/5;ctx.fillStyle='#b8c8e2';ctx.fillText(((t-origin)/1e6).toFixed(4)+' ms',x(t),13)}
 for(let e of rows){
 let [r,l,n,s,t,d]=e,y=24+r*dy+19*d;
 if(!d){ctx.fillStyle='#fff';ctx.fillText('Rank '+r,1,y+13)}
 if(t<=left||s>=right||(query&&!(n.toLowerCase().includes(query)||('l'+l)==query)))continue;
 let a=Math.max(65,x(s)),b=Math.max(a+1,Math.min(w,x(t)));
 ctx.fillStyle=n.includes('wait')?'#e94290':n=='allreduce'?'#ffbf62':/2|dma/.test(n)?'#68abed':d?'#5ac6bb':'#9aaac0';
 ctx.fillRect(a,y,b-a,16);ctx.fillStyle='#061323';if(b-a>8*n.length+6)ctx.fillText(n,a+3,y+12);
 hits.push([a,b,y,e]);visible.push(e)
 }
 el('stats').textContent=((right-left)/1e6).toFixed(6)+' ms window | '+visible.length+' visible | '+rows.length+' rows including steps | origin '+origin+' ns';
 el('list').replaceChildren();
 for(let e of visible.sort((a,b)=>(b[4]-b[3])-(a[4]-a[3])).slice(0,100)){
 let tr=el('list').insertRow();for(let v of [e[0],e[1],e[2],e[3]-origin,e[4]-e[3],e[6],e.slice(7,10).join(' / ')])tr.insertCell().textContent=v;tr.onclick=()=>zoom(e)
 }
}
function hit(ev){return hits.findLast(([a,b,y])=>a<=ev.offsetX&&b>=ev.offsetX&&y<=ev.offsetY&&y+16>=ev.offsetY)?.[3]}
function zoom(e){if(e&&e[4]>e[3]){left=e[3];right=e[4];draw()}}
plot.onmousemove=ev=>{let e=hit(ev);el('info').textContent=e?'Rank '+e[0]+' | L'+e[1]+' | '+e[2]+' | '+(e[3]-origin)+' to '+(e[4]-origin)+' ns | '+(e[4]-e[3])+' ns | self '+e[6]+' ns':''};
plot.onclick=ev=>zoom(hit(ev));pick.onchange=el('reset').onclick=reset;el('filter').oninput=window.onresize=draw;
el('save').onclick=()=>{let a=document.createElement('a');a.href=URL.createObjectURL(new Blob([['rank,layer,name,start_ns,end_ns,depth,self_ns,a,b,c,parent,id',...rows.map(e=>e.join(','))].join('\\n')]));a.download=pick.value+'.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)};reset()
</script>"""
if __name__ == "__main__":
    main()
