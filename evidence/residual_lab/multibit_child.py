"""Only for variable-width D01 diagnostics. Not an interlock judge."""
import json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program,check
def evaluate(program,examples,queries):
    vm=Program.load(program)
    check(vm.dump()==program)
    counts=[[0,0],[0,0]]
    for x,y in examples:counts[vm.run(x)[-1]][y]+=1
    head=[int(b>a) for a,b in counts]
    pred=sum(head[vm.run(x)[-1]]<<j for j,x in enumerate(queries))
    return hashlib.sha256(program.encode()).hexdigest(),head,pred
if __name__=='__main__':
    artifacts,paid,queries=json.load(sys.stdin)
    print(json.dumps({k:evaluate(raw,paid,queries) for k,raw in artifacts.items()}))
