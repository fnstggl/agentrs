"""Fresh, isolated deployment. Only canonical VM data, paid rows, unlabeled goals."""
import json
from pathlib import Path
import sys
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from lab.graph import Program,check


def grade(raw,paid,goals):
    vm=Program.load(raw)
    check(vm.dump()==raw and len(vm.initial)<=16)
    x=[vm.run(w)[-1] for w,y in paid]
    y=[v for w,v in paid]
    size=len(x)
    denom=size*sum(z*z for z in x)-sum(x)**2
    cross=size*sum(z*v for z,v in zip(x,y))-sum(x)*sum(y)
    slope=cross/denom if denom else 0.
    intercept=(sum(y)-slope*sum(x))/size
    def predict(goal):
        # Integer products before division keep half-even decisions reproducible.
        num=sum(y)*denom+cross*(size*vm.run(goal)[-1]-sum(x))
        value=round(num/(size*denom)) if denom else round(intercept)
        return max(0,min(1000,value))
    return [sha256(raw.encode()).hexdigest(),intercept,slope,list(map(predict,goals)),
            len(vm.ops)*(sum(len(w) for w,_ in paid)+sum(map(len,goals)))]


if __name__=='__main__':
    programs,paid,goals=json.load(sys.stdin)
    print(json.dumps({k:grade(v,paid,goals) for k,v in programs.items()},allow_nan=False))
