"""Use the literal mean over the other 63 positions on the original paid tapes."""
import json
from pathlib import Path
import resource,sys
import numpy as np
from lab.graph import check
from work.route import atomic,canonical,digest,commit_once
from rollup.practice import now,since
from .disagree import source
from .weigh import MODES,advance,weights


def run(root,tag,end=500):
    check(tag in MODES and 0<=end<=500)
    src = root/'outlook'
    old = json.loads((root/('cost-'+tag)/'lock').read_bytes())
    index = json.loads((src/'index').read_bytes())
    check(len(index)==500 and old['data']==digest(canonical(index)))
    check(old['prior']['sources']==source() and old['shifted']==(tag=='shuffled'))
    check(old['code']==digest(Path('receiver/weigh.py').read_bytes()))
    lock = dict(old,others=digest(Path('receiver/others.py').read_bytes()))
    out = root/('cost63-'+tag)
    out.mkdir(exist_ok=True)
    commit_once(out/'lock',canonical(lock))
    path = out/'checkpoint'
    state,steps = np.zeros((3,8)),[]
    if path.exists():
        c = json.loads(path.read_bytes())
        check(c['lock']==lock)
        steps = c['steps']
        state = np.asarray(c['state'])
        check(not steps or state[0].tolist()==steps[-1]['theta'])
    for j in range(len(steps),end):
        t = now()
        data = json.loads((src/f'{j}.json').read_bytes())[0]
        check(digest(canonical(data))==index[j])
        raw = (src/f'{j}.raw').read_bytes()
        check(digest(raw)==data['arrays'])
        a = np.frombuffer(raw,dtype='<i4').reshape(20,64,9)
        x,y = a[:,:,:8]/(256*63),a[:,:,8]/16.
        if lock['shifted']:
            y = np.roll(y,10,axis=0)
        read = since(t)
        t = now()
        objective,g,state = advance(j+1,state,x,y)
        steps.append(dict(step=j+1,loss=float(objective),grad=g.tolist(),theta=state[0].tolist(),
                     weights=weights(state[0]).tolist(),read=read,update=since(t),
                     peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
        if len(steps)%25==0 or len(steps)==end:
            atomic(path,canonical(dict(lock=lock,steps=steps,state=state.tolist())))
    if len(steps)==500:
        commit_once(out/'steps.json',canonical(steps))
    print(tag,len(steps),weights(state[0]))


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
