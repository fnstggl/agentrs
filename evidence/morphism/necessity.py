"""Post hoc target-directed trace. A bound on emitting the physical table, not its equivalents."""
from collections import Counter
import base64
import json
import lzma
import numpy as np
from lab.patch_editor import Programs,Tasks,expand,measure
from lab.worlds.patchbay import device
from lab.graph import check
from work.route import canonical,commit_once
from .diagnose import units,read,ROOT


def explain(row):
    base=row['base']
    n=len(base['graph'])
    target=device(row['key'],row['kind'])[1]
    truth=np.asarray(target['graph'])
    task=Tasks.pack(row['paid'][:16])
    start=Programs.start(base)
    outcomes=Counter()
    def visit(bank,edits):
        size=int(bank.count[0])
        differing=bank.table[0,:size]!=truth[:size]
        if not differing.any() and size==len(truth):
            outcomes['reached']+=1
            return edits,'reached'
        evidence=measure(bank,task)
        if not evidence.loss[0]:
            outcomes['premature']+=1
            return edits,'premature'
        if len(edits)==3:
            outcomes['depth']+=1
            return edits,'depth'
        slate=expand(bank,task,evidence)
        options=[]
        for i in range(len(slate.parent)):
            child=slate.bank.take([i])
            m=int(child.count[0])
            if m>len(truth) or child.lamp[0,:m].tolist()!=target['labels'][:m]:
                continue
            remaining=(child.table[0,:m]!=truth[:m])
            if (remaining & child.edited[0,:m]).any() or remaining.sum()>2-len(edits):
                continue
            options.append(visit(child,edits+[slate.token(i)]))
        if not options:
            outcomes['trail']+=1
            return edits,'trail'
        return max(options,key=lambda v:((v[1]=='reached'),len(v[0]),v[1]=='premature'))
    route,stop=visit(start,[])
    return dict(group=row['group'],kind=row['kind'],case=row['case'],stop=stop,route=route,
                reason=dict(outcomes))


if __name__=='__main__':
    table=Counter()
    out=[]
    for r,old in zip((r for r in units() if r['kind'] in ('compound','nested')),read('coverage'),strict=True):
        entry=explain(r)
        check([entry[z] for z in ('group','case','kind')]==[old[z] for z in ('group','case','kind')])
        table[entry['kind'],old['stage'],entry['stop']]+=1
        out.append(canonical(entry)+b'\n')
    print(table)
    commit_once(ROOT/'necessity.xz.b64',base64.b64encode(lzma.compress(b''.join(out)))+b'\n')
