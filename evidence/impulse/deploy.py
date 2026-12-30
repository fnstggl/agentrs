"""One-way deployment. Only serialized graphs, calibration response and inputs."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from lab.graph import Program
from lab.integer_batch import run

def deploy(g,w):
    # Shorter verification runs can also use the scalar reference.
    y=run(g,w)[:,-1].tolist()
    if y[0]!=g.run(w[0])[-1]:raise ValueError()
    return y

if __name__=='__main__':
    for line in sys.stdin:
        raw,calibration,x=json.loads(line)
        p=Program.load(raw)
        if calibration not in (0,64): raise ValueError()
        y=deploy(p,x)
        print(json.dumps(y if calibration==0 else [64-z for z in y]),flush=True)
