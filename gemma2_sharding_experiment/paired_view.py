"""Write a self-contained, interactive view of the paired Alice swarm."""
import base64
import json


def write_view(base, pairs):
    image = base64.b64encode(base.with_suffix(".png").read_bytes()).decode("ascii")
    # Only numbers and labels from the fixed plot vocabulary enter the script.
    data = json.dumps(pairs, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    base.with_suffix(".html").write_text(
        TEMPLATE.replace("{{image}}", image).replace("{{pairs}}", data), encoding="utf-8"
    )


TEMPLATE = """<!doctype html>
<html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Gemma 2 27B | Solver objective and GPU time</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef2f6;color:#18283e;font:15px system-ui,sans-serif}
header{background:#12243a;color:white;position:sticky;top:0;z-index:2;display:flex;align-items:center;
gap:1.6em;padding:.9em 2.5%;font-variant-numeric:tabular-nums;flex-wrap:wrap}
header div{min-width:8.4em}header div:first-child{flex:1;min-width:17em}
small{display:block;color:#b1ccdf;font-size:12px;margin-bottom:3px}b{font-weight:600}
button{color:white;border:1px solid #7295b4;background:transparent;border-radius:4px;padding:.55em;cursor:pointer}
main{width:100%;overflow-x:auto}figure{position:relative;max-width:2000px;min-width:1100px;margin:auto}
img{display:block;width:100%;user-select:none}svg{position:absolute;inset:0;width:100%;height:100%}
rect{fill:transparent;cursor:crosshair}line,circle{pointer-events:none;stroke:#0a8e82;stroke-width:2;vector-effect:non-scaling-stroke}
line{stroke-dasharray:4 3}circle{fill:none}footer{padding:1em 3%;color:#52657b}
@media(max-width:850px){header{font-size:13px;gap:.5em}header div:first-child{min-width:100%}}
</style>
<header aria-live="polite">
<div><small>Hover or tap a seed to compare its two values</small><b id="name">Select a point</b></div>
<div><small>Solver objective</small><b id="objective">—</b></div>
<div><small>Measured GPU time</small><b id="measured">—</b></div>
<div><small>Objective − measured</small><b id="difference">—</b></div>
<button id="prev" aria-label="Previous pair">←</button><button id="next" aria-label="Next pair">→</button>
</header>
<main><figure>
<img alt="Solver objectives beside measured GPU times for each mesh and workload" src="data:image/png;base64,{{image}}">
<svg viewBox="0 0 2000 1500" preserveAspectRatio="none" aria-label="Linked seed comparisons">
<g id="targets"></g><line id="guide"/><circle id="topPoint" r="6"/><circle id="bottomPoint" r="6"/>
</svg></figure></main>
<footer>Use the arrow keys to step through seeds. The score removes only the graph normalization constant.
A ring in the underlying chart marks alternate preallocation. Dashes indicate missing values.</footer>
<script>
const pairs={{pairs}}, el=id=>document.getElementById(id);
let index=0;
const seconds=x=>x===null?'Unavailable':x.toFixed(4)+' s';
function show(i){
 index=(i+pairs.length)%pairs.length;
 const [label,x1,x2,y1,y2,upper,lower,width,a,b,f]=pairs[index];
 el('name').textContent=label+(f===0.9?'':' · '+Math.round(100*f)+'% preallocation');
 el('objective').textContent=seconds(a);el('measured').textContent=seconds(b);
 el('difference').textContent=a===null||b===null?'—':(a>b?'+':'')+(a-b).toFixed(4)+' s';
 for(const [id,x,y] of [['topPoint',x1,y1],['bottomPoint',x2,y2]]){
   const dot=el(id);dot.style.display=y===null?'none':'';
   dot.setAttribute('cx',x);dot.setAttribute('cy',y??0);
 }
 const line=el('guide');
 for(const [k,v] of Object.entries({x1,x2,y1:y1??upper,y2:y2??lower}))line.setAttribute(k,v);
}
pairs.forEach(([label,x1,x2,y1,y2,upper,lower,width],i)=>{
 for(const x of [x1,x2]){
 const rect=document.createElementNS('http://www.w3.org/2000/svg','rect');
 for(const [k,v] of Object.entries({x:x-width/2,y:upper,width,height:lower-upper}))rect.setAttribute(k,v);
 rect.onpointerenter=()=>show(i);rect.onclick=()=>show(i);el('targets').appendChild(rect);
 }
});
el('prev').onclick=()=>show(index-1);el('next').onclick=()=>show(index+1);
document.addEventListener('keydown',e=>{if(e.key==='ArrowRight')show(index+1);if(e.key==='ArrowLeft')show(index-1)});
show(0);
</script></html>"""
