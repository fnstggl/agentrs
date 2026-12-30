"""Final aggregate diagnostic. No task identifiers or individual answers passed to learn()."""
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from subprocess import run
from time import process_time,monotonic
from collections import Counter
import numpy as np
from counts.recheck import statement, fields, deck
from lab.cofactors import closure, grammar, enumerate_programs, preferred, compile_vm, check, forecast, predict, N
from lab.record_search import BASE

HERE=Path(__file__).resolve().parent
ALT=(0,(),1,(),0)
ORDER=('parity','exchange','majority','dual','keep','relabel')

def sql(seed,kind):
    if kind not in ('exchange','majority'):return statement(seed,kind)
    g,a,b,c,d,e,f=[f'((id >> {q}) & 1)' for q in fields(seed)]
    h='(id & 1)'
    if kind=='exchange':
        yes,no=f'({h} OR {a}) != ({c} AND {f})',f'({d} AND {e}) != ({b} OR {f})'
    else:
        yes,no=f'(({h}+{a}+{c})>=2) != {f}',f'(({d}+{e}+{b})>=2) != {f}'
    return f'CASE WHEN {g} THEN ({yes}) ELSE ({no}) END'

def identify(x,y,codes,w):
    ms=enumerate_programs(x,y,codes,w)
    return [m for m in (BASE,ALT) if np.array_equal(forecast(m,np.array(x)),y)]+ms

def ask(candidates,batches,w):
    q=np.array(batches)
    if not candidates:return 0,[],[0]*len(q)
    ps=np.array([forecast(m,q) for m in candidates])
    w['question_predictions']+=ps.size
    scores=[len(col)**2-sum(v*v for v in Counter(col).values()) for col in ps.T]
    j=int(np.argmax(scores))
    return j,ps[:,j].tolist(),scores

def operators(m,ops):
    if not m[1]:return []
    return sorted({g for t in m[2::2] for _,_,g in preferred(t,ops)})

def choose(ms):
    return ms[0] if ms else BASE

def digest(b):
    return hashlib.sha256(b.encode()).hexdigest()

def deploy(raw):
    r=run([sys.executable,'-I','-S',str(HERE.parent/'lab'/'graph.py')],
          text=True,input=json.dumps([raw,list(range(N))]),capture_output=True,check=True)
    return np.array(json.loads(r.stdout))

def fit(p,x,y):
    def error(h):
        return int(np.sum((((h>>p[x])&1).sum(1)-y)**2))
    h=min((2,1,0,3),key=error)
    return h,error(h)

def learn(get,initial,pools,extra,ops,full,original,prior):
    t=process_time()
    x,y=list(initial),list(map(get,initial))
    work=Counter()
    codes=closure(ops)
    ms=identify(x,y,codes,work)
    events=[]
    used_full=False
    for pool in pools:
        if len(x)==12 and not ms:
            ms=identify(x,y,full,work)
            used_full=True
        j,pre,scores=ask(ms,pool,work)
        before=digest(json.dumps(ms))
        x.append(pool[j])
        y.append(get(x[-1]))
        events.append(dict(choice=j,prior=before,pre=pre,scores=scores))
        ms=[m for m,v in zip(ms,pre) if v==y[-1]]
    if not ms and not used_full:
        ms=identify(x,y,full,work)
        used_full=True
    lock=choose(ms)
    raw=compile_vm(lock,False,prior,ops)
    elapsed=process_time()-t
    t=process_time()
    cold=Counter()
    # Rebuild from scratch on 16 pooled observations, including the full
    # grammar regardless of whether the simpler one already suffices.
    whole=identify(x,y,full,cold)
    simple=[m for m in whole if not m[1] or (m[2] in codes and m[4] in codes)]
    fixed=[m for m in whole if not m[1] or (m[2] in original and m[4] in original)]
    check(ms==(whole if used_full else simple))
    check(lock==choose(simple or whole))
    cold_time=process_time()-t
    # A pooled solver with the exact same small grammar and escalation rule.
    t=process_time()
    fast=Counter()
    again=identify(x,y,codes,fast) or identify(x,y,full,fast)
    fast_time=process_time()-t
    check(again==(simple or whole))
    models=dict(live=lock,cold=choose(simple or whole),broad=choose(whole),
                old=choose(fixed),reuse=choose(simple),cut=lock,restored=lock)
    rec=dict(ops=ops,acquired=operators(lock,ops),size=len(codes),events=events,
             expanded=used_full,live_work=work,cold_work=cold,cpu=[elapsed,cold_time,fast_time],fast_work=fast,
             n=[len(fixed),len(simple),len(whole)],models=models,arms={})
    # Only the heads may see the next sixteen replies.
    for n in (16,32):
        if n==32:
            x.extend(extra)
            y.extend(map(get,extra))
            # Exact all-32 solution by joining on first 12 and checking all
            # remaining rows. Share only the cold enumeration, never live state.
            extra_ok=lambda m: np.array_equal(forecast(m,np.array(x[16:])),y[16:])
            models['pooled32']=choose(list(filter(extra_ok,simple)) or list(filter(extra_ok,whole)))
            rec['pooled32']=models.pop('pooled32')
        arms={}
        for name,m in (models if n==16 else {**models,"pooled32":rec["pooled32"]}).items():
            b=compile_vm(m,name=='cut',prior,ops)
            if name in ('live','restored'):check(raw==b)
            z=deploy(b)
            if name!='cut':check(np.array_equal(z,predict(m,np.arange(N))))
            h,cost=fit(z,np.asarray(x),np.array(y))
            arms[name]=dict(graph=digest(b),head=h,error=cost,pred=(h>>z)&1)
        rec['arms'][n]=arms
    rec['Y']=y
    return rec,x

def case(seed,kind,ops,full,original,prior):
    start=monotonic()
    q=sql(seed,kind)
    db=sqlite3.connect(':memory:')
    db.execute('create table events(id integer primary key)')
    paid=0
    def get(row):
        nonlocal paid
        check(len(row)==len(set(row))==31 and min(row)>=0 and max(row)<N and paid<32)
        paid+=1
        db.execute('delete from events')
        db.executemany('insert into events values (?)',[(i,) for i in row])
        return db.execute('select count(*) from events where '+q).fetchone()[0]
    rec,x=learn(get,deck(seed+533000,8),[deck(seed+589000+107*i,24) for i in range(8)],
                deck(seed+623000,16),ops,full,original,prior)
    check(paid==32)
    db.execute('delete from events')
    db.executemany('insert into events values (?)',[(i,) for i in range(N)])
    truth=np.array([v for v, in db.execute('select '+q+' from events order by id')])
    db.close()
    unseen=sorted(set(range(N)).difference(*x))
    for arms in rec['arms'].values():
        for a in arms.values():
            ok=a.pop('pred')==truth
            a.update(total=int(ok.sum()),test=int(ok[unseen].sum()))
    rec.update(kind=kind,seed=seed,test=len(unseen),wall=monotonic()-start)
    return rec

def main(out,seeds):
    out.mkdir(exist_ok=True)
    start=process_time()
    prior=json.loads((HERE.parent/'counts'/'composed.json').read_text())['train']['memory']
    ops=sorted(set(sum(prior,[])))
    orig=closure(ops)
    full=grammar()
    print('build cpu',process_time()-start,ops,len(orig),len(full),flush=True)
    for seed in seeds:
        growth=ops
        for i,kind in enumerate(ORDER):
            path=out/f'{seed}_{kind}.json'
            if path.exists():raise FileExistsError(path)
            # Recipient inputs independently reassigned for the second task.
            s=seed+10000 if i==1 else seed
            r=case(s,kind,growth if i==1 else ops,full,orig,ops)
            if i==0:growth=sorted(set(ops+r['acquired']))
            with path.open('x') as f:
                json.dump(r,f,separators=(',',':'))
                f.write('\n')
            print(seed,kind,r['n'],r['acquired'],r['arms'][16]['live']['total'],round(r['wall'],3),flush=True)

if __name__=='__main__':main(Path(sys.argv[1]),range(int(sys.argv[2]),int(sys.argv[3])))
