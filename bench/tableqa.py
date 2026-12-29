"""The sustained test's questions as a fixed set. tableqa.py PORT LABEL: 64 questions on one table of 90 rows, 24 behind ~12K tokens, 12 behind ~45K; temperature 0, low effort, 12 at once. Texts -> results/tableqa/LABEL.json (generated data only)"""
import json,os,random,re,sys,urllib.request
from concurrent.futures import ThreadPoolExecutor
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); port,label=sys.argv[1:3]; os.makedirs(R+'/results/tableqa',exist_ok=True)
def http(p,b=None): return json.load(urllib.request.urlopen(urllib.request.Request(f'http://127.0.0.1:{port}{p}',json.dumps(b).encode() if b else None,{'Content-Type':'application/json'}),timeout=600))
model=http('/v1/models')['data'][0]['id']; C=['red','blue','green','amber']; K=['first id','sum','highest','nth id']
def make(i,tables,n):
    g=random.Random(9000+i); T=[[(f'{g.choice("abcdefghjk")}{g.randrange(1000,9999)}',g.randrange(100),g.choice(C)) for _ in range(n)] for _ in range(tables)]; w=g.randrange(tables); c=g.choice(C); q=i%4; s=[r for r in T[w] if r[2]==c][:6]
    Q,A=[(f'the id of the first {c} row',s[0][0]),(f'the sum of the scores of the first {len(s)} {c} rows',str(sum(r[1] for r in s))),(f'the highest score among the first {len(s)} {c} rows',str(max(r[1] for r in s))),(f'the id of the {len(s)}th {c} row',s[-1][0])][q]
    return dict(kind=K[q],want=A,text='\n\n'.join(f'Table {k+1}:\nid,score,colour\n'+'\n'.join(','.join(map(str,r)) for r in t) for k,t in enumerate(T))+f'\n\nIn table {w+1}, what is {Q}?')
J=[('one table',make(i,1,90)) for i in range(64)]+[('12K',make(100+i,14,90)) for i in range(24)]+[('45K',make(200+i,15,300)) for i in range(12)]
def go(j):
    r=http('/v1/chat/completions',dict(model=model,messages=[{'role':'system','content':'You answer questions about the tables in this conversation. End with a line `ANSWER: <value>`.'},{'role':'user','content':j[1]['text']}],reasoning_effort='low',temperature=0,max_tokens=2500)); x=r['choices'][0]['message'].get('content') or ''
    a=re.findall(r'ANSWER:[\s*`]*([\w.]+)',x); return dict(size=j[0],kind=j[1]['kind'],want=j[1]['want'],got=a[-1] if a else None,prompt=r['usage']['prompt_tokens'],tokens=r['usage']['completion_tokens'],text=x)
with ThreadPoolExecutor(12) as e: O=list(e.map(go,J))
json.dump(O,open(f'{R}/results/tableqa/{label}.json','w')); S=lambda f:f"{sum(o['got']==o['want'] for o in O if f(o))}/{sum(1 for o in O if f(o))}"
print(json.dumps(dict(label=label,model=model,all=S(lambda o:1),**{s:S(lambda o:o['size']==s) for s in('one table','12K','45K')},**{k:S(lambda o:o['kind']==k) for k in K},none=sum(o['got'] is None for o in O))))
for f in sorted(os.listdir(R+'/results/tableqa')):
    if f!=label+'.json': q=json.load(open(f'{R}/results/tableqa/{f}')); print(json.dumps(dict(a=label,b=f[:-5],same_text=f"{sum(x['text']==y['text'] for x,y in zip(O,q))}/{len(O)}")))
