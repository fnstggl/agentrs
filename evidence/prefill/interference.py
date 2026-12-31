"""After grading only, account for new errors and tested versus extrapolated links."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
from lab.bindings import unpack
from lab.infix import apply_head
from lab.prefill import OBSERVED,check
from work.route import canonical,digest
from .host import reference,answers,goals,KINDS
from .screen import load,BUYERS,links


def value(mode,entries):
    if not entries:
        return 0
    return entries[-1] if mode=='last' else min(6,sum(entries))


def explain(x,y,q,truth,spec,flag,graph,selected,base):
    k = graph['model'][0]
    recovered = links(graph['model'])
    target = links(spec)
    check(selected['sha']==graph['sha'])
    _,_,writers,_,read,mask,_ = unpack(x,y)
    seen = np.zeros_like(target)
    seen[writers[mask],np.broadcast_to(read[:,None],mask.shape)[mask]] = True
    c = Counter()
    for a,tally in (('seen',seen),('unseen',~seen)):
        for b,field in (('true',target),('false',~target)):
            c[a+'-'+b] = int((recovered&field&tally).sum())
    for i,w in enumerate(q):
        r = w[-1]-154
        p = [divmod(v-7,7) for v in w[1:-2]]
        real = [v for u,v in p if target[u,r]]
        used = [v for u,v in p if recovered[u,r]]
        shared = [v for u,v in p if recovered[u,r] and target[u,r]]
        extras = [v for u,v in p if recovered[u,r] and not target[u,r]]
        args = [value(spec[0],real),value(k,used),value(k,shared),value(spec[0],shared),0]
        a,b,d,e,f = [int(OBSERVED[r%7,v]) for v in args]
        if flag:
            a,e,f = 6-a,6-e,6-f
        if selected['flag']:
            b,d = 6-b,6-d
        check([a,b,f]==[truth[i],selected['answers'][i],base['answers'][i]])
        c['hits'] += int(b==a)
        c['empty'] += int(f==a)
        c['repair'] += int(b==a and f!=a)
        c['break'] += int(b!=a and f==a)
        c['no-false-writes'] += int(d==a)
        c['right-rule'] += int(e==a)
        if b!=a and f==a:
            c['spurious'] += int(len(real)==0)
            c['actual-zero-or-collision'] += int(len(real)>0)
        if b!=a and d==a:
            check(len(extras)>0)
            c['removed-error'] += 1
            c['obscured'] += int(value(k,shared)!=0)
            c['created'] += int(value(k,shared)==0)
        if b==a and d!=a:
            c['lost-accident'] += 1
    check(c['hits']==c['empty']+c['repair']-c['break'])
    check(c['no-false-writes']==c['hits']+c['removed-error']-c['lost-accident'])
    return c


def run(root):
    data = {}
    for buyer in BUYERS:
        for g in range(16):
            q = goals(g)
            for k in KINDS[3:]:
                name = f'{g}-{k}.json'
                cold = load(root/'buy'/buyer/name)[0]
                hot = load(root/'effects'/buyer/name)[0]
                tape = cold['tape']
                check(digest(canonical(tape))==hot['tape'])
                truth = answers(g,k,q)
                spec,flag = reference(g,k)
                for n in (16,32):
                    m = str(n)
                    h = load(root/('eval'+m)/buyer/name)[0]
                    c = load(root/m/buyer/name)[0]
                    check(h['truth']==c['truth']==digest(canonical(truth)))
                    for arm in ('live','local','prior','extended'):
                        source,grades = (hot,h) if arm=='live' else (cold,c)
                        s = grades['scores'][arm+'-'+m]
                        point = source['locks'][m]['graphs'][arm]
                        base = c['scores']['direct-'+m]
                        metrics = explain(tape['x'][:n],tape['y'][:n],q,truth,spec,flag,point,s,base)
                        data.setdefault(f'{buyer}.{k}.{m}.{arm}',[]).append(metrics)
    return data


if __name__=='__main__':
    print(canonical(run(Path(sys.argv[1]))).decode())
