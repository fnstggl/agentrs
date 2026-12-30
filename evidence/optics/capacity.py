"""Post-hoc audit only. Are residuals caused by destroyed distinctions?"""
from lab.optics_read import truth
from collections import Counter,defaultdict
import json
from pathlib import Path

def conflicts(g,y):
    by=defaultdict(Counter)
    for j,z in enumerate(y):
        by[tuple((j&m).bit_count() for m in g)][z]+=1
    return sum(min(c[0],c[1]) for c in by.values())

def audit(h):
    y=truth(h['perm'])
    out={}
    for name,d in h['jobs'].items():
        fixed=json.loads(d['heads']['fixed16'][0])
        live=json.loads(d['chosen'])
        wires=set()
        for i in range(9):
            for j in range(i):
                if any(m>>i&1 and m>>j&1 for m in fixed):
                    diff=sum(v!=y[name][x^(1<<i)^(1<<j)] for x,v in enumerate(y[name]) if x>>i&1 and not x>>j&1)
                    if diff:wires.add((i,j,diff))
        out[name]=[conflicts(live,y[name]),conflicts(fixed,y[name]),len(wires)]
    return out
if __name__=='__main__':
    rows=[audit(json.loads(Path('optics',f'{i}.json').read_text())) for i in range(69510,69526)]
    for name in rows[0]:
        print(name,Counter(tuple(r[name]) for r in rows))
