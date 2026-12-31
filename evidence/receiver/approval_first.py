"""Direct-first measurements. Reuse the same pre-outcome commitment and cold fits."""
from pathlib import Path
import resource
import sys
from work.route import canonical,commit_once,digest
from rollup.practice import now,since
from .screen import KINDS,port,lock,code,grade,load,check
from .inquiry import purchase
from .review.approval import Posterior


def run(root,phase):
    check(phase in ('buy','16','32'))
    src = code()
    for path in ('receiver/inquiry.py','receiver/approval_first.py','receiver/review/approval.py',
                 'receiver/marginal.md'):
        src[path] = digest(Path(path).read_bytes())
    folder = root/'buy'/'approval'
    out = root/phase/'approval'
    out.mkdir(exist_ok=True,parents=True)
    if phase!='buy':
        check(load(folder/'key')==src and len(list(folder.glob('*.json')))==80)
    commit_once(out/'key',canonical(src))
    for g in range(16):
        for k in KINDS:
            name = f'{g}-{k}.json'
            if (out/name).exists():
                continue
            t = now()
            bill = {}
            if phase=='buy':
                tape,elapsed = purchase(Posterior(),port(g,k))
                check(all(len(w)==2 for w in tape['x'][2:16]))
                bill.update(acquire=since(t),inference_ns=elapsed)
                data = dict(tape=tape,locks={})
                for n in (16,32):
                    data['locks'][str(n)],bill[str(n)] = lock(tape['x'][:n],tape['y'][:n])
            else:
                data = grade(g,k,int(phase),load(folder/name)[0])
            bill.update(total=since(t),peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            commit_once(out/name,canonical([data,bill]))
        print(phase,g,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
