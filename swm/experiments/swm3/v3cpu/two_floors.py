"""Screen: does an invented operation make a further one findable? Origins with quantities U2(U1(a, b), c), 8 problems of one origin, judged at the ninth (V63). two_floors.py SCRATCH TRAINING ORIGINS u1>u2,... TAG"""
import sys,time,json; sys.path[:0]=['src']
import torch, numpy as np; torch.set_num_threads(1)
from swm2.v3cpu import space as SP, lives as LI, practice as PR, programs as PG, cultures as CU, invent as IN
from swm2.investigation import episodes as E, sources as SO
S,s,B=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); combos=[c.split('>') for c in sys.argv[4].split(',')]
m=PR.load(f'rel.learned.{s}',True); sp=SP.load('space.waves12'); D=E.D
def deep(u1,u2):
    def made(key,fams,steps=1,foreign=False,taste=None):
        r=SO.rng('floors',*key); d=int(r.integers(6,11)); G=[]
        for _ in range(2):
            a=[int(i) for i in r.permutation(d)[:3]]; G.append((u2,(u1,a[0],a[1]),a[2]))
        return dict(d=d,made=G,fam=str(fams[int(r.integers(len(fams)))]),k=int(r.integers(2,E.C+1)),turn=np.eye(d),active=np.array(sorted(set().union(*(PG.uses(p) for p in G)))),unit=np.exp(r.normal(0,1.5,d)),zero=r.normal(0,3,d))
    return made
def std(z): return (z-z.mean(0))/(z.std(0)+1e-9)
class Floors:
    """A library over the inputs and, beside them, the outputs of ``op`` on its best pairs"""
    def __init__(s,op,true=None,dom=None,space=sp,most=6): s.op,s.true,s.dom,s.space,s.most=op,true,dom,space,most; s.raw=[]; s.base=PG.Library(m,words={'w':op} if op else {}); s.top=None; s.cols=[]
    def ext(s,raw):
        x=s.base.view(raw) if s.true is None else raw/s.dom['unit']-s.dom['zero']
        if not s.cols: return raw
        return np.concatenate([raw]+[np.asarray(s.op(x[:,a],x[:,b]))[:,None] for a,b in s.cols],1)
    def rest(s,raw,y,k,live):
        raw=raw[:,:int(np.flatnonzero(live).max())+1]; s.d=raw.shape[1]; s.raw.append((raw,y,k)); T=len(s.raw); s.base.rest(raw,y,k,np.ones(s.d,bool))
        if T&(T-1)==0 or s.top is None:
            if s.true is not None: s.cols=s.true
            elif T>=2:
                P=[('w',a,b) for a in range(s.d) for b in range(s.d) if a!=b]; s.base._weigh(P); P.sort(key=lambda p:-sum(s.base.record[p])); got=[]
                for p in P:
                    if len(got)<s.most and {p[1],p[2]} not in [set(q) for q in got]: got.append((p[1],p[2]))
                s.cols=got
            s.top=PG.Library(m,space=s.space)
            for r,yy,kk in s.raw: s.top.rest(s.ext(r),yy,kk,np.ones(s.d+len(s.cols),bool))
        else: s.top.rest(s.ext(raw),y,k,np.ones(s.d+len(s.cols),bool))
    def quantities(s,raw,D): return s.top.quantities(s.ext(raw[:,:s.d]),D)
class Told:
    def __init__(s,dom): s.dom=dom
    def rest(s,*a): pass
    def quantities(s,raw,D):
        x=raw[:,:s.dom['d']]/s.dom['unit']-s.dom['zero']; Z=np.zeros((len(raw),D),np.float32)
        for j,p in enumerate(dict.fromkeys(s.dom['made'])): Z[:,j]=PG.standard(PG.run(p,x,LI.UNKNOWN))
        return Z
def found(u1):
    try: W=torch.load(f'{S}/reseek_{u1}.pt'); return SP.Point(sp,W['learned, searched again'])
    except Exception: return None
rows=[]
for u1,u2 in combos:
    LI.made,keep=deep(u1,u2),LI.made; P,dom,_=LI.life(('floors0',u1,u2,s),B,9,fams=E.HELD_FAM,steps=1,unknown=True); LI.made=keep; other={'length':'wave','wave':'nearer','nearer':'angle','angle':'length'}[u1]; T1=LI.UNKNOWN[u1]
    fd=found(u1)
    for b in range(B):
        t0=time.time(); dm=dom[b]; tr=list(dict.fromkeys((p[1][1],p[1][2]) for p in dm['made']))
        A={'given':PG.Library(m),'invent on inputs':PG.Library(m,space=sp),'found word, invent on inputs':PG.Library(m,space=sp,words={'w':fd}),'told word and pairs, given only':Floors(T1,tr,dm,space=None),'told word and pairs, invent':Floors(T1,tr,dm),'true word, invent on top':Floors(T1),'found word, invent on top':Floors(fd),'wrong word, invent on top':Floors(found(other)),'told all':Told(dm)}
        L={a:[] for a in A}
        for t in range(9):
            ep={q:v[b:b+1] for q,v in P[t].items()}
            if t>=4:
                eps=[{k:v for k,v in ep.items() if isinstance(v,torch.Tensor)}]
                for a,l in A.items(): L[a].append(CU.judged(m,eps,[l.quantities(np.concatenate([ep['raw'][0],ep['rawq'][0]]),D)])[0])
                L.setdefault('none',[]).append(CU.judged(m,eps,[np.zeros((len(ep['raw'][0])+len(ep['rawq'][0]),D),np.float32)])[0])
            if t<8:
                for l in A.values(): l.rest(ep['raw'][0],ep['y'][0].numpy(),int(ep['k'][0]),ep['sd'][0].numpy()>0)
        r=dict(u1=u1,u2=u2,b=b,loss={a:np.mean(v,0).round(4).tolist() for a,v in L.items()}); rows.append(r); json.dump(rows,open(f'{S}/floors_{s}_{sys.argv[5]}.json','w'),default=float)
        print(u1,u2,b,{a:round(float(v[-1]),3) for a,v in r['loss'].items()},round(time.time()-t0),'s',flush=True)
A=list(rows[0]['loss']); print('MEAN',{a:np.mean([r['loss'][a] for r in rows],0).round(3).tolist() for a in A})
