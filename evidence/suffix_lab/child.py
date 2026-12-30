"""Clean interpreter. No simulator, reference states, task metadata or query labels."""
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program,check

def fresh(text,data,questions):
    p=Program.load(text)
    check(p.dump()==text)
    counts=[[0,0],[0,0]]
    for w,y in data:
        for f,v in zip(p.run(w),y,strict=True):
            counts[f][v]+=1
    head=[int(b>a) for a,b in counts]
    return dict(counts=counts,head=head,bits=[[head[z] for z in p.run(q)] for q in questions])

if __name__=='__main__':
    graphs,data,goals=json.load(sys.stdin)
    print(json.dumps({a:fresh(g,data,goals) for a,g in graphs.items()}))
