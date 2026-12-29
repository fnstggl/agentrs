from common import *
import collections
rows=load('stream-dev'); S=[r for r in rows if 'arm' in r]; logs=[r for r in rows if 'log' in r]
D={(r['world'],r['stream'],r['origin'],r['arm']):r for r in S}
W=range(16)
def val(w,st,g,a,ps=range(3,8),c=2): return np.mean([D[w,st,g,a]['loss'][p][c] for p in ps])
seed={r['world']:r['seed'] for r in S}
def contrast(a,b,gs=range(8,16),ps=range(3,8),c=2,op=None,ret=False,cond=None):
    """b - a (positive: a saves) per stream"""
    x=[];G=[]
    for w in W:
        for st in (0,1):
            v=[val(w,st,g,b,ps,c)-val(w,st,g,a,ps,c) for g in gs if (op is None or D[w,st,g,a]['operation']==op) and (cond is None or cond(w,st,g))]
            if v: x.append(np.mean(v)); G.append((seed[w],w,st))
    x=np.array(x)
    wm={}; 
    for v,g in zip(x,G): wm.setdefault(g[1],[]).append(v)
    wv=[np.mean(v) for v in wm.values()]
    tm={}
    for w,v in wm.items(): tm.setdefault(seed[w],[]).append(np.mean(v))
    tv=[np.mean(v) for v in tm.values()]
    if ret: return x,G,wv,tv
    return s(t(x))+' str| '+s(t(wv))+' wor| '+(s(t(tv)) if len(tv)>1 else '')+' tr| boot '+s(boot(x,G))+' tr '+' '.join(f'{v:+.3f}' for v in tv)+f' | streams>0 {np.mean(x>0):.2f} n{len(x)}'
arms=['given','within','stream','grouped','pooled','recent','swap','told']
print('mean loss at 32, problems 5-9, origins 9-16')
for a in arms: print(f"  {a:8}",*[f"{np.mean([val(w,st,g,a,c=c) for w in W for st in (0,1) for g in range(8,16)]):.4f}" for c in range(3)], 'first half', f"{np.mean([val(w,st,g,a) for w in W for st in (0,1) for g in range(8)]):.4f}")
print('MAIN contrasts (other - stream)')
for b in arms:
    if b!='stream': print(f"  {b:8}",contrast('stream',b))
print('recent vs within', contrast('recent','within')); print('pooled vs within', contrast('pooled','within')); print('swap vs within',contrast('swap','within')); print('grouped vs within',contrast('grouped','within')); print('told over within',contrast('told','within')); print('within over given',contrast('within','given'))
print('per operation')
for op in ('length','angle','wave','nearer'):
    for b in ('within','swap','grouped','recent','pooled','told'):
        print(f"  {op:7}{b:8}",contrast('stream',b,op=op))
print('leave one op out, stream over within / swap')
for op in ('length','angle','wave','nearer'):
    for b in ('within','swap'): print('  without',op,b,contrast('stream',b,cond=lambda w,st,g:D[w,st,g,'stream']['operation']!=op))
print('by halves / quarters stream over within')
for gs in (range(0,4),range(4,8),range(8,12),range(12,16),range(0,8)): print('  origins',gs,contrast('stream','within',gs=gs))
x1,_,w1,t1=contrast('stream','within',ret=True); x0,_,w0,t0=contrast('stream','within',gs=range(8),ret=True)
print('growth 2nd-1st half', s(t(x1-x0)),'worlds',s(t(np.array(w1)-w0)),'tr',s(t(np.array(t1)-t0)))
print('all problems 2-9 late origins', contrast('stream','within',ps=range(8))); print('problems 2-4', contrast('stream','within',ps=range(3)))
for c in (0,1): print('cut',c, contrast('stream','within',c=c), '\n     swap',contrast('stream','swap',c=c))
has=lambda w,st,g: D[w,st,g,'swap']['words']>0
print('swap has words in', np.mean([has(w,st,g) for w in W for st in (0,1) for g in range(8,16)]), 'stream has', np.mean([D[w,st,g,'stream']['words']>0 for w in W for st in (0,1) for g in range(8,16)]))
print('swap words==stream words', np.mean([D[w,st,g,'swap']['words']==D[w,st,g,'stream']['words'] for w in W for st in (0,1) for g in range(8,16)]), 'mean words', {a:np.mean([D[w,st,g,a]['words'] for w in W for st in (0,1) for g in range(8,16)]) for a in arms})
print('swap restricted',contrast('stream','swap',cond=has))
print('KIN')
tot=right=n2=0; words=[]; assigned=[]; opsets=[]
byop=collections.Counter(); prom=collections.Counter(); rev=collections.Counter(); prop=collections.Counter()
for l in logs:
    have=set(); n=0
    for w,k in l['kin'].items():
        c=collections.Counter(k); right+=max(c.values()); tot+=len(k); n+=len(k); have.add(c.most_common(1)[0][0]); byop[c.most_common(1)[0][0]]+=len(k)
    words.append(len(l['kin'])); assigned.append(n); opsets.append(len(have))
    for e in l['log']: {'promote':prom,'revise':rev,'propose':prop}[e['stage']][e['kept']]+=1
print('kin',tot,'right',right,right/tot,'words per stream',np.mean(words),collections.Counter(words),'origins in some word of 16',np.mean(assigned),'ops covered',collections.Counter(opsets),byop)
print('promote',prom,'revise',rev,'propose',prop)
print('per training kin right',{sd:(lambda q:sum(max(collections.Counter(k).values()) for k in q)/sum(len(k) for k in q))([k for l in logs if l['seed']==sd for k in l['kin'].values()]) for sd in (1,2,3,4)})
print('max |stream-within| at origin 0..3',[max(abs(np.array(D[w,st,g,'stream']['loss'])-np.array(D[w,st,g,'within']['loss'])).max() for w in W for st in (0,1)) for g in range(4)])
# use of a word
use=lambda r,pre:any(pre in k for k in r['kept'])
print('kept uses a word: stream',np.mean([use(D[w,st,g,'stream'],'new') for w in W for st in (0,1) for g in range(8,16)]),'swap',np.mean([use(D[w,st,g,'swap'],'new') for w in W for st in (0,1) for g in range(8,16)]))
