import numpy as np
from feasibility import practice
from core import run
import sys,json
def fixed(p):return p if type(p)==int else (p[0],fixed(p[1]),fixed(p[2]))
def main():
    rows=list(map(json.loads,open(sys.argv[1])))
    assert [(r['seed'],r['d']) for r in rows]==[(i,d) for i in range(7200,7224) for d in (3,5,6)]
    for r in rows:
        p,x,y=practice(r['seed'],r['d'])
        assert fixed(r['target'])==p
        for name,a in r['arms'].items():
            g=run(fixed(a['selected']),x)
            n=32 if name=='full' else 16
            assert (g[:n]==y[:n]).sum()==a['fit'] and (g[32:]==y[32:]).sum()==a['grade']
    for d in (3,5,6,'all'):
        g=[r for r in rows if d=='all' or r['d']==d]
        print(d,'n',len(g),'arm correct perfect target-generated nonfinal-held / total-nonfinal CPU ticks')
        for k in rows[0]['arms']:
            a=[r['arms'][k] for r in g]
            pos=[r['terms'].index(r['target']) for r in g]
            nt=sum(len(r['terms'])-1 for r in g)
            print(k,sum(t['grade'] for t in a),sum(t['grade']==128 for t in a),
                sum(j in t['trace'][-1]['available'] for j,t in zip(pos,a)),
                sum(len(set(t['trace'][-1]['kept'])-{j}) for j,t in zip(pos,a)),nt,
                round(sum(t['cpu'] for t in a),4),sum(t['work']['ticks'] for t in a))
if __name__=='__main__':main()
