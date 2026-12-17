from pathlib import Path
import json,csv
read=lambda name:list(csv.DictReader(open(name+'.csv',encoding='utf-8-sig')))
table={k:[r for r in read('details') if r['arm']==k] for k in dict.fromkeys(r['arm'] for r in read('details'))}
assert all(len(x)==59 for x in table.values())
html="""<!doctype html>
<html lang=zh-CN><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>动态词表与预填充对照</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1120px;padding:4vw;font:15px/1.6 -apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;background:#f6f7f9;color:#132a3e;font-variant-numeric:tabular-nums}
header{letter-spacing:.08em;color:#567184;font:600 13px monospace}h1{font-size:clamp(21px,4vw,38px);margin:10px 0 0}p{color:#495f73;margin:4px 0 14px}
section{background:white;border:1px solid #dce6ec;padding:18px;margin:14px 0;border-radius:14px}
select{font:inherit;border:1px solid #a0b6c7;background:white;padding:6px;margin:5px;border-radius:6px}
#score{display:flex;flex-wrap:wrap;gap:20px}b{display:block;font-size:23px}h2{font-size:18px;margin:0 0 4px}table{min-width:780px;width:100%;white-space:nowrap;border-collapse:collapse;text-align:right;font-size:14px}
td,th{border-bottom:1px solid #e1e6ea;padding:7px 8px}td:first-child,th:first-child{text-align:left}
.chosen{background:#e4f6f1;color:#09594f}td.graph{width:25%}.track{position:relative;height:15px;background:#eaf0f4;border-radius:4px}.fill{height:100%;background:#799bb7;border-radius:4px}.chosen .fill{background:#0f827a}
.bad{color:#a74317}.good{color:#106e60}
</style>
<header>2026-12-17　/　2 × V100 SXM2　/　250 W × 2</header>
<h1>动态草稿词表和预填充融合</h1>
<p>Qwen4-35B-A3B · Q5_K_XL · DFlash2 · 21/19 分层 · INT8 KV · 单请求 · 零输入复用</p>
<label>基准<select id=base><option value=A>原版 A</option><option value=P>上轮 P</option></select></label>
<label>对照<select id=arm></select></label>
<label>范围<select id=scope><option value=all>原有 56 条</option><option value=graded>计分 54 题</option><option value=low>低档推理 44 题</option><option value=code>Python 长代码</option><option value=zh>中文长文</option><option value=retrieval>三条长检索</option><option value=high>额外高档推理 3 题</option></select></label>
<section id=score></section>
<section><h2>同题对照</h2><p id=legend></p><div style="overflow:auto"><table><thead><tr><th>版本</th><th>生成速度</th><th>tok/s</th><th>草稿接受率</th><th>短表使用率</th><th>读入秒数</th><th>验证轮数</th><th>每轮 token</th><th>每轮 ms</th><th>总请求秒数</th></tr></thead><tbody id=groups></tbody></table></div></section>
<section><h2>逐题表现</h2><label>顺序<select id=order><option value=normal>原始顺序</option><option value=fast>节约最多</option><option value=slow>变慢最多</option></select></label>
<div style="overflow:auto"><table><thead><tr><th>任务</th><th>输入</th><th>生成</th><th>窗口</th><th>接受率</th><th>基准 ms</th><th>对照 ms</th><th>节省 ms</th><th>读入节省 ms</th><th>对原版一致</th><th>评分</th></tr></thead><tbody id=detail></tbody></table></div></section>
<p>速度按引擎生成 token 合计除以生成时间合计。接受率按接受的草稿总数除以提出的草稿总数，包含引擎的后缀提议。请求总时间包括输入处理及服务开销。追加的高思考档题不计入原有成绩。两条长输出只检查一致性。每种方案完整测量一次。</p>
<script>
const data=PAYLOAD,labels={A:"线上原版",P:"上轮自适应",J:"成对展开",H:"32K 词表",X:"32K + 展开",Y:"16K + 展开",Q:"展开 + 注意力门控",Z:"32K + 展开 + 门控"};
const keys=Object.keys(data);const $=id=>document.getElementById(id),slice={all:[0,56],graded:[0,54],low:[4,48],code:[54,55],zh:[55,56],high:[56,59]};
for(const k of keys)$('arm').add(new Option(k+' · '+labels[k],k));
const sum=(r,k)=>r.reduce((s,v)=>s+Number(v[k]),0),speed=r=>sum(r,'tokens')*1000/sum(r,'ms'),accept=r=>100*sum(r,'accept')/Math.max(1,sum(r,'attempts'));
$('arm').value=keys.reduce((a,b)=>speed(data[a].slice(0,56))>=speed(data[b].slice(0,56))?a:b);
function draw(){
 const a=$('base').value,b=$('arm').value,rs=k=>$('scope').value==='retrieval'?[48,49,53].map(i=>data[k][i]):data[k].slice(...slice[$('scope').value]),r=rs(b),ref=rs(a);
 const gain=100*(speed(r)/speed(ref)-1),same=r.filter(x=>x.same=='True').length,limit=speed(ref)*1.4,max=Math.max(limit,...keys.map(k=>speed(rs(k))));
 $('score').innerHTML=[['生成吞吐变化',(gain>=0?'+':'')+gain.toFixed(2)+'%'],['草稿接受率',accept(r).toFixed(2)+'%'],['生成用时',(sum(r,'ms')/1000).toFixed(3)+' 秒'],['请求总耗时',sum(r,'seconds').toFixed(2)+' 秒'],['与原版一致',same+' / '+r.length]].map(([k,v])=>'<div>'+k+'<b>'+v+'</b></div>').join('');
 $('legend').textContent='选中基准提速 40% 对应 '+limit.toFixed(2)+' tok/s。切换范围可查看接受率和每轮产出的关系。';
 const row=(values,c='')=>'<tr class="'+c+'">'+values.map(x=>'<td>'+x+'</td>').join('')+'</tr>';
 $('groups').innerHTML=keys.map(k=>{let t=rs(k),n=sum(t,'windows');return row([k+' · '+labels[k],'<div class="track"><div class="fill" style="width:'+100*speed(t)/max+'%"></div></div>',speed(t).toFixed(2),accept(t).toFixed(2)+'%',sum(t,'rounds')?(100*sum(t,'compact')/sum(t,'rounds')).toFixed(1)+'%':'—',(sum(t,'pp_ms')/1000).toFixed(3),n,(sum(t,'tokens')/n).toFixed(3),(sum(t,'ms')/n).toFixed(3),sum(t,'seconds').toFixed(3)],k==b?'chosen':'')}).join('');
 const d=r.map((x,i)=>[x,ref[i],Number(ref[i].ms)-Number(x.ms)]),o=$('order').value;
 if(o!='normal')d.sort((x,y)=>(o=='fast'?-1:1)*(x[2]-y[2]));
 $('detail').innerHTML=d.map(([x,t,n])=>row([x.case,x.prompt,x.tokens,x.windows,accept([x]).toFixed(1)+'%',t.ms,x.ms,'<span class="'+(n<0?'bad':'good')+'">'+n+'</span>',Number(t.pp_ms)-Number(x.pp_ms),x.same=='True'?'是':'否',x.case.startsWith('decode_extra')?'—':x.passed=='True'?'通过':'未通过'])).join('');
}
document.querySelectorAll('select').forEach(x=>x.onchange=draw);draw();
</script></html>"""
Path('compare.html').write_text(html.replace('PAYLOAD',json.dumps(table,separators=(',',':')).replace('<','\\u003c')))
