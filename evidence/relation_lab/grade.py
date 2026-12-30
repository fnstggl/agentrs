"""One-way D01 deployment. No synthesis, source, or target labels."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'lab'))
from graph import Program

def grade(raw,w,y,qs):
    g=Program.load(raw)
    bins=[[0,0],[0,0]]
    for x,a in zip(w,y,strict=True):
        bins[g.run(x)[-1]][a]+=1
    head=[int(a<b) for a,b in bins]
    return head,[head[g.run(x)[-1]] for x in qs]
if __name__=='__main__':
    for line in sys.stdin:print(json.dumps(grade(*json.loads(line))),flush=True)
