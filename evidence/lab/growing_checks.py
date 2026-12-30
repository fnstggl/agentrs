"""Post-registration controls. Read the archived transcripts. Never query new labels for inference."""
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from .layer_check import grade,truth,vm
from .layer_rule import N,build,compile_rule
from .growing_oracle import catalog
from .growing import Belief,calibrate,expand
from .growing_trial import arms
from .graph import check
from .layer_summary import stats


def library(rows):
    # Same 79 masks as panel 1.
    def key(mask):
        tally={}
        for x,y in rows:
            tally[x&mask]=tally.get(x&mask,0)+2*y-1
        return -sum(map(abs,tally.values())),mask.bit_count(),mask
    s=min((s for s in range(1<<N) if s.bit_count()<=2),key=key)
    return build(s,rows,False)


def template(rows):
    # Deliberately favorable control with NO job type input. Shortest consistent
    # positive cascade, allowing both signs for a single wire. Lexical ties.
    for k in range(N):
        if len({(x>>k&1)^y for x,y in rows})==1:
            return [k,0,1]
    for size in (3,5):
        pool=catalog('config' if size==3 else 'both',False)
        for x,y in rows:
            bits=(x>>pool)&1
            pred=np.where(bits[:,1],bits[:,2],bits[:,0])
            if size==5:
                pred=np.where(bits[:,3],bits[:,4],pred)
            pool=pool[pred==y]
            if not len(pool):
                break
        if len(pool):
            a,b,c,*more=pool[0].tolist()
            inner=[b,[a,0,1],[c,2,3]]
            return inner if not more else [more[0],inner,[more[1],4,5]]
    raise AssertionError('outside fixed library')


def isolated(p,probes,directory):
    # A fresh process and a copy of the standard-library-only VM per graph.
    proc=subprocess.run([sys.executable,'-I','-S','-c',WORKER],cwd=directory,
        input=json.dumps([p,probes]),text=True,capture_output=True,check=True)
    check(json.loads(proc.stdout)==vm(p)[probes].tolist())


WORKER=Path(__file__).with_name('graph.py').read_text().split("if __name__=='__main__':")[0]+"""
raw,probes=json.load(sys.stdin)
p=Program.load(raw)
print(json.dumps([p.run([(x>>i)&1 for i in range(12)]+[0])[-1] for x in probes]))
"""


def reconstruct(task,meta):
    live=task['live']
    h,j=live['h'],live['j']
    for mode in ('live','cut','blind','untaught'):
        log=task[mode]
        prior=(.35,.5) if mode=='untaught' else meta['prior']
        rows=log['rows']
        rng=np.random.default_rng([h,j,147])
        for i,event in enumerate(log['trace']):
            b=Belief.batch(rows[:8+i])
            offers=rng.choice(4096,96,replace=False)
            if mode=='blind':
                offers[0]=meta['blind'][i]
            z,_,p=b.compute(prior,offers)
            index=0 if mode in ('cut','blind') else int((p*(1-p)).argmax())
            check(event['test']==offers[index]==rows[8+i][0])
            check(event['p']==p[index] and event['evidence']==z)
            check(event['structure']==b.graph(prior)[0])
            if i==0 and mode!='untaught':
                check(event['structure']==live['trace'][0]['structure'])
        b=Belief.batch(rows[:16])
        tree=b.graph(prior)[0]
        for m in ('16','32'):
            check(tree==log['read'][m]['arms']['live']['tree'])
    design=np.random.default_rng([h,j,901]).choice(4096,512,replace=False)
    for m in ('16','32'):
        b=Belief.batch(live['rows'][:int(m)])
        tree=b.graph(meta['prior'])[0]
        expanded,extra=expand(b,meta['prior'],tree,design)
        bank=live['read'][m]['arms']
        check(bank['expanded_cold']['tree']==expanded and bank['expanded_cold']['extra']==extra)
        check(bank['cut']['tree']==bank['live']['tree'][1])


def inspect(paths):
    data=[]
    check(len(paths)==8)
    with TemporaryDirectory() as tmp:
        for h,path in enumerate(paths,86201):
            with open(path) as f:
                meta,*tasks,cost=map(json.loads,f)
            check(h==meta['h'] and len(tasks)==20)
            check(list(calibrate(meta['cases'])[0])==meta['prior'])
            seen=set()
            for task in tasks:
                reconstruct(task,meta)
                live=task['live']
                j,k=live['j'],live['kind']
                check(h==live['h'] and j in range(4) and (j,k) not in seen)
                seen.add((j,k))
                truth_table,_=truth(h,j,k)
                out=dict(h=h,kind=k,j=j)
                rows=live['rows']
                probes=np.random.default_rng([h,j,415]).choice(4096,32,replace=False).tolist()
                frozen=template(rows[:16])
                for m in (16,32):
                    bank=live['read'][str(m)]['arms']
                    for name in ('live','expanded'):
                        a=bank[name]
                        isolated(compile_rule(a['tree'],a['weights']).dump(),probes,tmp)
                    prefix=rows[:m]
                    def score(tree):
                        return grade(tree,arms(tree,prefix),prefix,truth_table)[0]/4096
                    # Change only the prior, equivalent to reversing the odds of
                    # a positive wire. Keep the original refit and its tie rule.
                    b=Belief.batch(prefix)
                    fixed=b.graph((.35,.9))[0]
                    check(fixed==bank['restart']['tree'])
                    for label,tree in [('fixed',fixed),('reverse',b.graph((.35,.1))[0]),
                            ('small',library(prefix)),('cascade',template(prefix)),('held',frozen)]:
                        out[label+str(m)]=score(tree)
                    keep=np.ones(4096,bool)
                    keep[[x for x,y in rows]]=False
                    pool={name:bank[name] for name in ('live','expanded','restart','shortest')}
                    pool['held']=arms(frozen,prefix)
                    for label,arm in pool.items():
                        pred=vm(compile_rule(arm['tree'],arm['weights']).dump())
                        out['novel_'+label+str(m)]=float((pred[keep]==truth_table[keep]).mean())
                    out['live_minus_held'+str(m)]=score(bank['live']['tree'])-out['held'+str(m)]
                data.append(out)
    draws=np.random.default_rng(862).integers(8,size=(20000,8))
    summary={}
    for k in sorted(set(r['kind'] for r in data)):
        rows=[r for r in data if r['kind']==k]
        check(len(rows)==32)
        summary[k]={label:stats(np.array([r[label] for r in rows]),draws)
                    for label in rows[0] if label not in ('h','j','kind')}
    return dict(isolated=len(data)*4,probes_each=32,stats=summary,rows=data)


if __name__=='__main__':
    print(json.dumps(inspect(sys.argv[1:]),separators=(',',':')))
