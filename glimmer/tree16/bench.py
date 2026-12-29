import os,sys,time,json,base64,urllib.request as u,urllib.error,hashlib,random,io
from pathlib import Path

port=int(sys.argv[1]); mode=sys.argv[2]
def call(path,b=None):
 r=u.Request('http://127.0.0.1:%d'%port+path,data=json.dumps(b,ensure_ascii=False).encode() if b else None,headers={'Authorization':'Bearer '+os.environ['STRATA_API_KEY'],'Content-Type':'application/json'})
 try:return json.load(u.urlopen(r,timeout=215))
 except urllib.error.HTTPError as e:print(e.code,e.read()[:220]);raise
def run(label,msgs,tools=None,temp=0.6):
 b=dict(model='muse-glimmer-1.5-30b',messages=msgs,max_tokens=1600,temperature=temp,seed=137,reasoning_effort='high')
 if tools:b['tools']=tools
 t=time.monotonic(); a=call('/v1/chat/completions',b); dt=time.monotonic()-t
 c=a['choices'][0];m=c['message'];r=call('/metrics')['requests'][0]
 v={k:r.get(k) for k in 'prompt_tokens reused output_tokens first_engine_token_s duration_s decode_tok_s drafts_offered drafts_accepted finish'.split()}
 v['decode_ms']=r.get('decode_ms');v['reasoning_hash']=hashlib.sha256((m.get('reasoning_content') or '').encode()).hexdigest();v.update(label=label,wall=round(dt,3),answer=(m.get('content') or '')[:12000],tools=m.get('tool_calls',[]))
 v['usage']=a['usage'];print(json.dumps(v,ensure_ascii=False),flush=True)
 return v
if mode=='image':
 for n in [224]:
  f=Path(sys.argv[3])
  img='data:image/png;base64,'+base64.b64encode(f.read_bytes()).decode()
  run('rgb'+str(n),[dict(role='user',content=[dict(type='text',text='只回答这张图中从左到右的三种彩色条的颜色，不要回答背景颜色。'),dict(type='image_url',image_url={'url':img})])],temp=0)
if mode in ('agent','code','diag'):
 rng=random.Random(817)
 records=''.join('src/view%d.ts line %d: warning %d width=%dpx height=%dpx\n'%(i%52,i,rng.randrange(800),rng.randrange(900),rng.randrange(700)) for i in range(2490))
 sysmsg=dict(role='system',content='你是代码助手。依据观测到的日志和任务做准确的工具调用。以下是工作区检查记录。\n'+records)
 tools=[dict(type='function',function=dict(name='read_file',description='读取指定相对路径的文件',parameters={'type':'object','properties':{'path':{'type':'string'}},'required':['path']}))]
 if mode=='agent':run('tool',[sysmsg,dict(role='user',content='请直接调用工具读取 src/pie-preview.ts，暂时不要改代码。')],tools)
 sysmsg['content']+='已读取文件并继续编码。以下是工具返回的额外记录。'+records[:1450]+'\n'
 if mode!='diag':run('code',[sysmsg,dict(role='user',content='用 Python 编写 filter_items(xs)，xs 是有 id 和 width 字段的字典列表，按 id 去重，保留最后一次出现的记录及其相对顺序，然后过滤掉 width 小于 32 的记录。不能修改输入。只输出代码。')],tools)
 sysmsg['content']+='第二次工具返回的额外记录。'+records[1450:6000]+'\n'
 if mode!='code':run('diagnose',[sysmsg,dict(role='user',content='请求日志：预填充 83s，随后在图片编码期间超过 300 秒没有回复。基于这三项信息，用中文列出两项能区分网络超时与图片处理瓶颈的实验和验证指标。不要把猜测当作结论，200 字以内。')],tools)

if mode=='smoke':
 run('greedy',[dict(role='user',content='只写一个 Python 函数 merge_ranges(xs)，合并重叠的闭区间并按起点升序返回，输入可能为空。')],temp=0)
 run('sample',[dict(role='user',content='用中文说明怎么判断图片读取超时是预填充过慢还是网络问题，写两条建议，限100字。')])
 run('ring',[dict(role='user',content=('ABC 17 24 XYZ\n'*600)+'\n只回答数字。37乘以19再加8等于多少？')],temp=0)
