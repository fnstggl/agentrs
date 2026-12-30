"""Development challenge on the original tapes, separate from the screen audit."""
import base64
from hashlib import sha256
import json
import lzma
from pathlib import Path
import numpy as np

if __package__:
    from . import reader as r
    from ..public_filter import restrict
else:
    import reader as r
    from public_filter import restrict


def ambiguity(base,filtered,paid):
    n = len(base['graph'])
    def parse(script):
        m = n+int(script[-1]!=4)
        graph = [list(script[i:i+4]) for i in range(0,4*m,4)]
        y = base['labels']+([script[-1]] if m>n else [])
        r.check(r.matches(graph,y,paid),'unpaid change')
        return graph,y
    scripts = sorted(set(map(bytes,filtered)))
    g,a = parse(scripts[0])
    worst = 0
    conflict = None
    for script in scripts[1:]:
        h,b = parse(script)
        distance = 4**9-r.hits(g,a,h,b)
        if distance>worst:
            worst = distance
            conflict = h,b
    if conflict is None:
        return len(scripts),None
    h,b = conflict
    separate = r.split(g,a,h,b)
    possible = []
    for w,_ in paid:
        suffix = r.split(g,a,h,b,prefix=w)
        if suffix is not None:
            possible.append((len(suffix),w,suffix))
    if possible:
        _,prefix,suffix = min(possible)
    else:
        prefix,suffix = [],separate
    probe = prefix+suffix
    lamps = [r.observe(g,a,probe)[-1],r.observe(h,b,probe)[-1]]
    r.check(lamps[0]!=lamps[1],'separating suffix')
    return len(scripts),dict(disagreements=worst,base=base,graphs=[g,h],lamps=[a,b],
            prefix=prefix,suffix=suffix,terminal=lamps,shortest=separate)


def summary():
    originals,rows,pilot = r.files()
    raw = lzma.decompress(base64.b64decode(Path('morphism/rival.xz.b64').read_bytes()))
    logged = list(map(json.loads,raw.splitlines()))
    r.check([(q['key'],q['kind']) for q in logged]==list(rows),'challenger cohort')
    rivals = {(q['key'],q['kind']):q for q in logged}
    result = {}
    keys = sorted({i for i,k in rows})
    for key in keys:
        initial = r.script_bank(r.world(key,'keep')[0])
        for k in r.KINDS:
            source,rival = originals[key,k],rivals[key,k]
            r.check(r.sha(source)==rival['source'],'provenance')
            base,target = r.world(key,k)
            data = r.transcript(source['fixed'],key,target)
            bank,steps = initial,0
            prior = None
            for n in (16,32):
                log = rival['caps'][str(n)]
                paid = data[:n]
                if r.matches(base['graph'],r.refit(base['graph'],paid),paid):
                    r.check(k in r.KINDS[2:] and log['info']==dict(method='base'),'base shortcut')
                    selected = first = base['graph']
                    count,witness = 1,None
                else:
                    bank,visited = r.filter_bank(base,bank,data[n-16:n])
                    steps += visited
                    filtered,bill = restrict(base,bank)
                    choices,counts,kept = r.rank(base,filtered,paid,len(initial))
                    info = dict(method='vote',steps=steps,bill=bill,**counts)
                    r.check(log['info']==info,'rival bank')
                    actual = bytes(sum(target['graph'],[])+([target['labels'][-1]]
                                  if k=='nested' else [0]*4+[4]))
                    r.check(actual in set(map(bytes,filtered)),'lost actual script')
                    selected,first = choices['main'],choices['first']
                    count,witness = ambiguity(base,filtered,paid)
                row = r.grade(selected,paid,target)
                base_line = r.grade(first,paid,target)
                r.check(log['g']==selected and log['q']==[row['q'],row['exact']],'rival')
                if n==16:
                    prior = selected
                else:
                    fixed = r.grade(prior,paid,target)
                    r.check(rival['caps']['frozen']==[fixed['q'],fixed['exact']],'rival frozen')
                block = result.setdefault(f'{k}_{n}',dict(multiple=0,disagreement=0,
                    first=[0,0],vote=[0,0],witness=None))
                block['multiple'] += int(count>1)
                for label,info in [('first',base_line),('vote',row)]:
                    block[label][0] += round(info['q']*(4**9))
                    block[label][1] += int(info['exact'])
                if witness:
                    block['disagreement'] += 1
                    fitted = [r.refit(g,paid) for g in witness['graphs']]
                    if fitted==witness['lamps'] and (not block['witness'] or
                            witness['disagreements']>block['witness']['disagreements']):
                        block['witness'] = dict(key=key,paid=r.sha(paid),**witness)
    return dict(original=pilot,rival=sha256(raw).hexdigest(),by_kind=result)


if __name__=='__main__':
    print(json.dumps(summary(),sort_keys=True))
