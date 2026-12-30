"""Clean D01 deployment. Accept only graphs, public paid rows and integer inputs."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lab'))
from graph import Program

def run(raw,words):
    g=Program.load(raw)
    for w in words:
        if type(w)!=int or not 0<=w<2**24:
            raise ValueError('bad input')
        yield sum(int(v)<<j for j,v in enumerate(g.run([(w>>i)&1 for i in range(24)])[14:]))

def refit(raw,words,y,qs):
    bins=[[0,0],[0,0]]
    for p,r in zip(run(raw,words),y,strict=True):
        for i in range(10):
            bins[(p>>i)&1][(r>>i)&1]+=1
    head=[int(a<b) for a,b in bins]
    return head,[sum(head[(p>>i)&1]<<i for i in range(10)) for p in run(raw,qs)]

if __name__=='__main__':
    for s in sys.stdin:
        print(json.dumps(refit(*json.loads(s))),flush=True)
