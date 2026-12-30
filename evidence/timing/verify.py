"""Independent end-point runner. Reads frozen VM and paid labels only."""
import json,sys
from lab.graph import Program
import numpy as np

def fit(p,seen):
    values=np.array(Program.load(p).run(list(range(4096))))
    idx,y=np.array(seen).T
    def head(a):return (y-a*values[idx]).var()
    a=min([1,-1],key=head)
    b=(y-a*values[idx]).mean()
    return [int(a),float(b)],np.rint(a*values+b).astype(int)

if __name__=='__main__':
    for s in sys.stdin:
        seen,programs=json.loads(s)
        for p in programs:
            w,y=fit(p,seen)
            print(json.dumps([w,y.tolist()],separators=(',',':')))
