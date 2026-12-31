"""Issue one immutable graph per procedure. Head calibration is always separate."""
import sys
from lab.reservation import build
from .port import ORIGINAL,history
from .records import read,archive,digest,measure,canonical,require


def emit(kind,jobs,edit='intact'):
    vm = build(kind,jobs,edit)
    return dict(kind=kind,jobs=jobs,raw=vm.dump(),edit=edit,nodes=len(vm.ops),
                cells=len(vm.initial),units=len(vm.ops)+sum(len(n[2]) for n in vm.ops if n[0]=='gather'))


def base(g,k):
    from .host import world
    arms = {}
    for name,args in [('start',('single',ORIGINAL)),('oracle',world(g,k)[:2])]:
        out,fee = measure(emit,*args)
        arms[name] = dict(out,cost=fee)
    return arms


def conventional(x,y):
    from .rival import solve
    arms = {}
    for n,tag in [(16,''),(32,'-cold')]:
        d,cost = measure(solve,x[:n],y[:n])
        for label,choice in [('rival',d),('first',d['work']['first'])]:
            row,fee = measure(emit,choice['kind'],choice['jobs'])
            total = dict(cpu=cost['cpu']+fee['cpu'],wall=cost['wall']+fee['wall'],
                         kib=max(cost['kib'],fee['kib']))
            arms[label+tag] = dict(row,cost=total,fit=cost,emission=fee,work=d['work'])
    return arms


def solve_case(stage,tape):
    x,y = tape['x'],tape['y']
    history(x,y,32)
    require(tape['sha']==digest(canonical([x,y])),'history')
    g,k = tape['g'],tape['k']
    if stage=='base':
        arms = base(g,k)
    elif stage=='fit':
        arms = conventional(x,y)
    else:
        raise ValueError(stage)
    return dict(g=g,k=k,sha=tape['sha'],arms=arms)


if __name__=='__main__':
    stage,buyer = sys.argv[1:3]
    tapes = read('tapes-'+buyer)
    archive(stage+'-'+buyer,lambda g,k:solve_case(stage,tapes[g,k]))
