"""Clean process. Only wire programs, paid bundles, labels and unlabeled goals."""
import json,sys,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program,check

def evaluate(raw,X,Y,Z):
    vm=Program.load(raw)
    check(vm.dump()==raw)
    # Exactly 28 shifts of input bundles. All state read before writes.
    check(vm.initial==(0,)*28)
    check(vm.ops[:29]==(('input',),)+tuple(('read',i) for i in range(28)))
    check(vm.ops[29:57]==tuple(('write',i,i+2 if i<27 else 0) for i in range(28)))
    def predict(w):
        check(len(w)==29 and all(0<=x<64 for x in w))
        return vm.step(tuple(w[:-1]),w[-1])[1]
    counts=[[0,0],[0,0]]
    check(len(X)==len(Y))
    for w,y in zip(X,Y):counts[predict(w)][y]+=1
    head=[int(b>a) for a,b in counts]
    check(all(vm.run(w)[-1]==predict(w) for w in (X[0],X[-1],Z[0],Z[-1])))
    mask=sum(head[predict(w)]<<i for i,w in enumerate(Z))
    return dict(head=head,counts=counts,mask=mask,sha=hashlib.sha256(raw.encode()).hexdigest())

if __name__=='__main__':
    graphs,X,Y,Z=json.load(sys.stdin)
    print(json.dumps({k:evaluate(raw,X,Y,Z) for k,raw in graphs.items()}))
