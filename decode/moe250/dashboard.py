import json,csv
from pathlib import Path
def rows(f):
 return list(csv.DictReader(open(f+'.csv',encoding='utf-8-sig')))
a=rows('summary')
cases=rows('results')
arms={r['arm'][0]:[dict(name=x['case'],n=int(x['tokens']),input=int(x['prompt']),ms=int(x['ms']),pp=int(x['pp_ms']),wall=float(x['seconds']),same=all(v=='True' for k,v in x.items() if k.endswith('_same')),ok=x['passed']=='True') for x in cases if x['arm']==r['arm']] for r in a if r['group']=='all' and r['n']=='56'}
assert all([x['name'] for x in l]==[x['name'] for x in arms['A']] for l in arms.values())
html="""<!doctype html>
<html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>双 V100 · 250 W MoE 复测</title>
<style>
body{font:15px/1.7 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;color:#142e40;background:#f2f6f9;margin:auto;padding:4vw;max-width:1040px}
header{font:600 13px monospace;letter-spacing:.08em;color:#36596c}
h1{font-size:clamp(24px,4vw,38px);margin:12px 0 0}p{color:#456174;margin:4px 0 18px}select{font:inherit;background:white;border:1px solid #b5cbd7;border-radius:6px;padding:5px;margin:4px 12px 6px 4px;max-width:90%}
section{background:white;border:1px solid #dce6ec;padding:20px;border-radius:12px;margin:16px 0}#score{display:flex;flex-wrap:wrap;gap:22px;font-size:14px}
b{display:block;font-size:24px;font-variant-numeric:tabular-nums}
.bar{display:grid;grid-template-columns:minmax(123px,26%) auto 76px;align-items:center;gap:10px;margin:8px 0}
.bar span,.bar strong{font-size:14px;font-variant-numeric:tabular-nums}.track{background:#eff3f6;border-radius:3px;position:relative;height:21px}
.fill{background:#8daabe;border-radius:3px;height:21px}.active{background:#087d7a}.target{position:absolute;top:0;bottom:0;border-left:2px dashed #be732a}
h2{font-size:18px;margin:0 0 4px}table{width:100%;text-align:right;white-space:nowrap;border-collapse:collapse;font-variant-numeric:tabular-nums;font-size:14px}td,th{padding:6px 10px;border-bottom:1px solid #edf2f5}td:first-child,th:first-child{text-align:left}.bad{color:#a34022}.good{color:#087470}
</style><header>2026-12-17　/　2 × V100 SXM2　/　250 W × 2</header>
<h1>Qwen4 35B A3B 专家并行对照</h1>
<p>Q5_K_XL · INT8 KV · 单路请求 · 输入缓存复用为零</p>
<label>基准<select id=ref><option value=A>原版 A</option><option value=G>上轮门控并行 G</option></select></label>
<label>对照<select id=alt></select></label>
<label>范围<select id=scope><option value=all>全部 56 条</option><option value=graded>计分 54 题</option><option value=long>两条长输出</option></select></label>
<section id=score></section>
<section><h2>生成速度　tokens/s</h2><p id=legend></p><div id=chart></div></section>
<section><h2>逐题耗时　毫秒</h2>
<label>顺序<select id=sort><option value=default>原始顺序</option><option value=plus>节省时间最多</option><option value=minus>变慢最多</option></select></label>
<div style="overflow-x:auto"><table><thead><tr><th>任务</th><th>输入</th><th>生成</th><th>基准 ms</th><th>对照 ms</th><th>生成节省 ms</th><th>读入节省 ms</th><th>输出一致</th><th>评分</th></tr></thead><tbody id=data></tbody></table></div></section>
<p>生成速度按总生成 token 除以总生成秒数。请求总用时另含读入和服务开销。输出一致性始终对照原版的正文、工具、推理哈希、结束原因和用量。两条长输出只检查一致性，未评分。每个版本完整测量一次。</p>
<script>
const D=DATA_PLACEHOLDER, labels={A:"原版",G:"上轮门控并行",D:"两卡分别整理",F:"主卡统一分发",K:"下投影直接写回"};
const el=id=>document.getElementById(id),keys=Object.keys(D);
for(let k of keys)el("alt").add(new Option(k+" · "+labels[k],k));
el("alt").value=keys.reduce((a,b)=>D[a].reduce((t,r)=>t+r.ms,0)<D[b].reduce((t,r)=>t+r.ms,0)?a:b);
function draw(){
 let a=el("ref").value,b=el("alt").value,s=el("scope").value;
 const arr=k=>s=="all"?D[k]:s=="graded"?D[k].slice(0,54):D[k].slice(54);
 const sum=(k,v)=>arr(k).reduce((x,y)=>x+y[v],0),speed=k=>1000*sum(k,"n")/sum(k,"ms");
 let limit=speed(a)*1.4,scale=1.06*Math.max(limit,...keys.map(speed)),y=arr(b),gain=(speed(b)/speed(a)-1)*100;
 el("score").innerHTML=[["生成吞吐变化",(gain>=0?"+":"")+gain.toFixed(2)+"%"],["生成用时",(sum(b,"ms")/1000).toFixed(3)+" 秒"],["读入用时",(sum(b,"pp")/1000).toFixed(3)+" 秒"],["请求总用时",sum(b,"wall").toFixed(2)+" 秒"],["对原版输出一致",y.filter(x=>x.same).length+" / "+y.length]].map(x=>"<div>"+x[0]+"<b>"+x[1]+"</b></div>").join("");
 el("legend").textContent="虚线表示选定基准的 1.40 倍，即 "+limit.toFixed(2)+" tokens/s。";
 el("chart").innerHTML=keys.map(k=>'<div class="bar"><span>'+k+" · "+labels[k]+'</span><div class="track"><div class="fill '+(k==b?'active':'')+'" style="width:'+100*speed(k)/scale+'%"></div><div class="target" style="left:'+100*limit/scale+'%"></div></div><strong>'+speed(k).toFixed(2)+'</strong></div>').join("");
 const r=y.map((v,i)=>[v,arr(a)[i].ms,arr(a)[i].ms-v.ms,arr(a)[i].pp-v.pp]),order=el("sort").value;
 if(order!="default")r.sort((x,y)=>(order=="plus"?-1:1)*(x[2]-y[2]));
 el("data").innerHTML=r.map(([x,ms,saved,pp])=>"<tr>"+[x.name,x.input,x.n,ms,x.ms,'<span class="'+(saved<0?'bad':'good')+'">'+saved+'</span>',pp,x.same?'是':'否',x.name.startsWith("decode_extra")?'—':x.ok?'通过':'未通过'].map(v=>"<td>"+v+"</td>").join("")+"</tr>").join("");
}
document.querySelectorAll("select").forEach(s=>s.onchange=draw);draw();
</script></html>"""
Path('compare.html').write_text(html.replace('DATA_PLACEHOLDER',json.dumps(arms).replace('<','\\u003c')))
