"""SQLite and original Python graph VM cross-check. From evidence run
python -m counts.recheck. Designed after the Python worktree disconnected.
Creates no files. Uses the host only as a judge on already frozen answers.
"""
import json
import random
import sqlite3
from pathlib import Path
from subprocess import run
import sys
from lab.graph import Program, check

ROOT=Path(__file__).parent
N=4096

def fields(seed):
    return random.Random(seed).sample(range(1,12),7)

def statement(seed,kind):
    g,a,b,c,d,e,f=[f'((id >> {q}) & 1)' for q in fields(seed)]
    h='(id & 1)'
    if kind=='keep':return h
    if kind=='relabel':return f'1-{h}'
    yes,no={
        'fallback':(f'({h} OR {b}) AND NOT {c}',f'{d} AND ({e} OR {f})'),
        'override':(f'({h} = {b}) OR {c}',f'{d} != ({e} AND {f})'),
        'overlap':(f'({h} AND {a}) OR ({c} AND {f})',f'({d} AND {e}) OR ({b} AND {f})'),
        'dual':(f'({h} OR {a}) AND ({c} OR {f})',f'({d} OR {e}) AND ({b} OR {f})'),
        'stagger':(f'(({h} OR {a}) AND {c}) OR {f}',f'(({d} AND {e}) OR {b}) AND {f}'),
        'parity':(f'({h} != {a}) OR ({c} != {f})',f'({d} != {e}) OR ({b} != {f})')
    }[kind]
    return f'CASE WHEN {g} THEN ({yes}) ELSE ({no}) END'

def deck(seed,n):
    r=random.Random(seed)
    return [r.sample(range(N),31) for _ in range(n)]

def cases(seed,d):
    X=deck(seed+533000,8)
    X.extend(deck(seed+589000+107*i,24)[e['choice']] for i,e in enumerate(d['events']))
    X.extend(deck(seed+623000,16))
    return X

def compile_table(m,cut=False):
    # Independent lowering of the serialized branch partition to the D01 VM.
    g,a,b,c,d=m
    nodes=[['input']]
    def op(*args):
        nodes.append(list(args))
        return len(nodes)-1
    bits={}
    def bit(j):
        if j not in bits:bits[j]=op('gather',0,[(x>>j)&1 for x in range(N)])
        return bits[j]
    def side(s,t):
        if not s:return op('constant',t)
        ix=bit(s[-1])
        for j in reversed(s[:-1]):
            ix=op('combine',bit(j),op('affine',ix,2,0))
        return op('gather',ix,[(t>>i)&1 for i in range(1<<len(s))])
    selector=op('compare',bit(g),op('constant',1))
    never=op('compare',bit(g),op('constant',2))
    z=op('select',never if cut else selector,side(c,d),side(a,b))
    return Program(dict(initial=[],nodes=nodes,out=z)).dump()

def audit(db,d,outputs):
    seed=d['seed']
    q=statement(seed,d['kind'])
    X=cases(seed,d)
    db.execute('delete from sample')
    db.executemany('insert into sample values (?,?)',[(i,x) for i,row in enumerate(X) for x in row])
    ans=[v for v, in db.execute('select sum('+q+') from sample group by trial order by trial')]
    check(ans==d['Y'])
    domain=[v for v, in db.execute('select '+q+' from universe order by id')]
    unseen=set(range(N)).difference(*X)
    check(len(unseen)==d['test'])
    check(d['arms']['16']['live']['m']==d['arms']['32']['live']['m'])
    for n,arms in d['arms'].items():
        for name,obj in arms.items():
            raw=compile_table(obj['m'],name=='cut')
            if raw not in outputs:
                result=run([sys.executable,'-I','-S',str(ROOT.parent/'lab'/'graph.py')],
                    text=True,input=json.dumps([raw,list(range(N))]),capture_output=True,check=True)
                outputs[raw]=json.loads(result.stdout)
            p=outputs[raw]
            def loss(h):
                return sum((sum((h>>p[x])&1 for x in row)-y)**2 for row,y in zip(X[:int(n)],ans))
            h=min([2,1,0,3],key=loss)
            check(h==obj['head'] and loss(h)==obj['loss'])
            ok=[((h>>v)&1)==y for v,y in zip(p,domain)]
            check(sum(ok)==obj['all'] and sum(ok[x] for x in unseen)==obj['test'])

if __name__=='__main__':
    db=sqlite3.connect(':memory:')
    db.execute('create table sample(trial integer,id integer)')
    db.execute('create table universe(id integer)')
    db.executemany('insert into universe values (?)',[(i,) for i in range(N)])
    outputs={}
    for s in range(92210,92218):
        batch=json.loads((ROOT/'fresh'/f'{s}.json').read_text())
        check(all(r['seed']==s for r in batch))
        check([r['kind'] for r in batch]==['overlap','dual','stagger','parity','keep','relabel'])
        for r in batch:audit(db,r,outputs)
    db.close()
    print('Verified 48 tasks and',len(outputs),'distinct D01 graphs')
