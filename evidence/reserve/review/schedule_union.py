"""Post hoc union of the eleven bank families at 16 purchases on each tape."""
from pathlib import Path
import numpy as np

if __package__:
    from . import schedule_read as prior
else:
    import schedule_read as prior
c=prior.coverage
b,r,h=c.bank,c.r,c.h


def combined(root,name,held):
    tapes=r.read(root,'tapes-'+name)
    sources=(*prior.guided.MODES,*prior.switches.oracle.SOURCE)
    selected={key:{} for key in h.KEYS if key[1] in c.STRUCTURAL}
    for mode in sources:
        raw=r.read(root,mode+'-'+name)
        for key,d in selected.items():
            history=tapes[key]
            w=raw[key]['log']['16']
            h.check(w['prefix']==r.digest([history['x'][:16],history['y'][:16]]),'frozen purchase')
            for model in b.programs(w['bank'])[0]:
                d.setdefault(model,mode)
    result={kind:[] for kind in c.STRUCTURAL}
    for key,items in selected.items():
        goal=held[key]
        tape=tapes[key]
        x,y=tape['x'][:16],np.asarray(tape['y'][:16],np.uint8).ravel()
        truth=np.asarray(goal['y'],np.uint8).ravel()
        models=list(items)
        values=[]
        for first in range(0,len(items),72):
            group=models[first:first+72]
            tr,_=b.run(group,x)
            z,_=b.run(group,goal['x'])
            values.extend(c.mistakes(tr,y,z,truth))
        best=min(values)
        model=models[values.index(best)]
        head=r.head(h.evaluate(x,model),y.tobytes())
        check=r.classify(head,h.evaluate(goal['x'],model))
        h.check(sum(v!=u for v,u in zip(check,truth.tobytes()))==best,'best member rerun')
        result[key[1]].append(dict(g=key[0],members=len(items),errors=best,source=items[model],
                                       model=r.digest(model),all_losses=r.digest(values)))
    return result


if __name__=='__main__':
    root=Path('reserve')
    goals,_=r.cases(root)
    print(r.canonical({name:combined(root,name,goals) for name in prior.BUYERS}).decode())
