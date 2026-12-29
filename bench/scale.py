"""N agents at once. scale.py PORT LABEL [LEVELS] [TOKENS] [REPEAT] ; HOURLY_USD (0.384). Greedy, streamed, effort low; each level: a fresh run, then the same prompts again
(upstream's 1,000-token figures are the second of two runs). For each run:
 e2e_tps    all tokens / (first dispatch .. last reply ended): what a batch gets
 steady_tps tokens between the last reply's first token and the first reply's end, while every reply runs: upstream's definition for several conversations
Also draft acceptance, stalls, and over the steady window GPU load, PCIe, the server's CPU and, with M5_XSTAT, expert misses and the card's waits for the host."""
import json,os,subprocess,sys,threading,time,urllib.request
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); port,label=sys.argv[1:3]; arg=lambda i,d: sys.argv[i] if len(sys.argv)>i else d
levels=[int(x) for x in arg(3,'1,2,4,8,12,16').split(',')]; N=int(arg(4,'400')); reps=int(arg(5,'2')); USD=float(os.environ.get('HOURLY_USD','0.384'))
ST=json.load(open(R+'/run/state.json')); XS=(ST.get('extra_env') or {}).get('M5_XSTAT'); pg=os.getpgid(ST['pid'])
def req(p,b=None): return urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}{p}',json.dumps(b).encode() if b else None,{'Content-Type':'application/json'}),timeout=400)
model=json.load(req('/v1/models'))['data'][0]['id']
S=[('Python','Write a complete Python module implementing {} with type hints, docstrings and tests.',['an LRU cache with expiry','an interval tree','a text diff tool','a priority job queue','an INI parser','a Markdown table formatter']),
   ('JSON','Write a JSON array of 40 objects with id, name, city, email, tags and balance for {}. Only JSON.',['library members','shop customers','hotel guests','course students','clinic patients','fleet drivers']),
   ('prose','Write a long essay in plain English about {}.',['the history of lighthouses','how rivers shape cities','the invention of the clock','life in a mountain village','the trade in spices','learning to sail'])]
P=[a.format(b[k]) for k in range(6) for _,a,b in S]
def cpu():
    t=0
    for d in os.listdir('/proc'):
        if d.isdigit():
            try:
                if os.getpgid(int(d))==pg: f=open(f'/proc/{d}/stat').read().rsplit(')',1)[1].split(); t+=int(f[11])+int(f[12])
            except (OSError,IndexError): pass
    return t/os.sysconf('SC_CLK_TCK')
def one(i,out,go):
    b=dict(model=model,messages=[{'role':'user','content':P[i%len(P)]}],temperature=0,max_tokens=N,reasoning_effort='low',stream=True,stream_options={'include_usage':True}); go.wait(); t0=time.time(); ev=[]; u=tm=None
    for l in req('/v1/chat/completions',b):
        if not l.startswith(b'data: ') or l.strip()==b'data: [DONE]': continue
        d=json.loads(l[6:]); u=d.get('usage') or u; tm=d.get('timings') or tm
        for c in d.get('choices') or []:
            x=c.get('delta') or {}; n=len(x.get('content') or '')+len(x.get('reasoning_content') or x.get('reasoning') or '')
            if n: ev.append((time.time(),n))
    out[i]=(t0,ev,u,tm,time.time())
def run(n):
    out=[None]*n; go=threading.Event(); T=[threading.Thread(target=one,args=(i,out,go)) for i in range(n)]; [t.start() for t in T]
    mon=subprocess.Popen(['nvidia-smi','dmon','-s','put','-o','T'],stdout=subprocess.PIPE,text=True); gpu=[]
    threading.Thread(target=lambda:[gpu.append((time.time(),l.split())) for l in mon.stdout if not l.startswith('#')],daemon=True).start()
    c0,w0=cpu(),time.time(); go.set(); [t.join() for t in T]; c1,w1=cpu(),time.time(); mon.terminate(); mon.wait()
    if any(o is None or not o[1] or not o[2] for o in out): return dict(error='a reply failed')
    tok=[o[2]['completion_tokens'] for o in out]; a=max(o[1][0][0] for o in out); b=min(o[1][-1][0] for o in out); st=0; gaps=[]
    for o,k in zip(out,tok):
        ch=sum(e[1] for e in o[1]); st+=k*sum(e[1] for e in o[1] if a<e[0]<=b)/ch; gaps+=[y[0]-x[0] for x,y in zip(o[1],o[1][1:])]
    gaps.sort(); tt=sorted(o[1][0][0]-o[0] for o in out); wall=max(o[4] for o in out)-w0; dn=sum((o[3] or {}).get('draft_n') or 0 for o in out); da=sum((o[3] or {}).get('draft_n_accepted') or 0 for o in out)
    r=dict(tokens=sum(tok),e2e_tps=round(sum(tok)/wall,1),steady_tps=round(st/(b-a),1) if b-a>.5 else None,steady_s=round(b-a,1),ttft_p50=round(tt[len(tt)//2],2),ttft_max=round(tt[-1],2),gap_p95_ms=round(gaps[int(.95*len(gaps))]*1e3),gap_max_ms=round(gaps[-1]*1e3),
           draft_accept=round(da/max(dn,1),3),drafts_per_token=round(dn/sum(tok),2),usd_per_Mtok=round(USD*wall/3600/sum(tok)*1e6,3),cpus=round((c1-c0)/(w1-w0),1))
    g=[x[1] for x in gpu if a<x[0]<=b]
    if g:
        # -o T puts the time first: time gpu pwr gtemp mtemp sm mem enc dec jpg ofa rx tx
        m=lambda k:round(sum(float(x[k]) for x in g if x[k]!='-')/len(g)); r.update(gpu_w=m(2),gpu_pct=m(5),pcie_rx=round(m(-2)/1e3,1),pcie_tx=round(m(-1)/1e3,1))
    if XS and os.path.exists(XS):
        x=[j for j in map(json.loads,[l for l in open(XS) if l.endswith('}\n')]) if a<j['t']<=b]
        if len(x)>1:
            d={k:x[-1][k]-x[0][k] for k in x[0]}; s=max(d['steps'],1); r.update(steps_s=round(d['steps']/d['t'],1),rows_step=round(d['rows']/s,2),uses_step=round(d['uses']/s),miss_pct=round(100*d['miss']/max(d['uses'],1),1),miss_step=round(d['miss']/s,1),take_step=round(d['take']/s,1),
              transit_step=round(d['transit']/s,1),direct_step=round(d['direct']/s,1),stood_step=round(d['stood']/s,1),serve_us=round(1e6*d['serve_s']/max(d['stood'],1),1),lane_uses_step=round(d['lane_uses']/s,1),lane_us_layer=round(1e6*d['lane_s']/max(d['lane_layers'],1),1))
    return r
json.load(req('/v1/chat/completions',dict(model=model,max_tokens=96,messages=[{'role':'user','content':'Write a haiku about rain, then explain it.'}])))
for n in levels:
    for k in range(reps):
        o=dict(label=label,agents=n,run=k+1,**run(n),load=round(os.getloadavg()[0])); print(json.dumps(o),flush=True); open(R+'/results/scale.jsonl','a').write(json.dumps(o)+'\n')
