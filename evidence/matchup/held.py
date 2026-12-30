"""Hold out complete decisions until all exports for an episode are locked."""
from pathlib import Path
import json
import resource
import subprocess
import sys
from time import monotonic
from lab.graph import check
from work.route import canonical,commit_once,digest
from . import host,opposition
from .compile import encode
from .experiment import cpu
from .fit import configure,HISTORIES
from .propose import propose,models,POINTS
from .question import sha

TMP=Path(__file__).parent/'.cache'


def prepare(bank,paid,n):
    graphs,trace=propose(bank,paid[:n],n in (16,32))
    return dict(graphs=graphs,trace=trace,exports=opposition.seal(graphs))


def grade(items,tests):
    raw=[]
    index={}
    cases={}
    for n,(rows,models) in items.items():
        check(n==len(rows))
        axes={}
        for tag,spec in models.items():
            code=opposition.encode(spec)
            if code not in index:
                index[code]=len(raw)
                raw.append(code)
            axes[tag]=index[code]
        cases[str(n)]=[rows,axes]
    t=cpu()
    result=subprocess.run([sys.executable,'-m','matchup.grades'],input=canonical([raw,cases,tests]),
                          stdout=subprocess.PIPE,check=True)
    scores,stats=json.loads(result.stdout)
    check(set(scores)==set(cases))
    for n,(rows,axes) in cases.items():
        check(set(axes)==set(scores[n]))
        for k,j in axes.items():
            check(scores[n][k]['hash']==digest(raw[j].encode()))
    return scores,dict(stats,all_cpu=cpu()-t)


def unit(bank,notes,r):
    start,tick=cpu(),monotonic()
    h,k=r['group'],r['kind']
    paid=r['paid']
    data={}
    for n in POINTS:
        data[str(n)]=prepare(bank,paid,n)
        if n==16:
            lock=sha(data['16'])
    check(lock==sha(data['16']))
    frozen=dict(r['cap']['16']['graphs'],**data['16']['graphs'])
    cold=dict(r['cap']['32']['graphs'],**data['32']['graphs'])
    # Independent host actions are generated only after policy return.
    g,flip=host.draw(h)[k]
    check(all(host.answer(g,flip,a,b)==y for a,b,y in paid))
    test=host.stream(h,'goals',512,10)+host.stream(h,'balanced-goals',512,10,True)
    check(len({sha(z) for z in test})==1024)
    goals=[[encode(a,b),host.answer(g,flip,a,b)] for a,b in test]
    items={n:(paid[:n],data[str(n)]['graphs']) for n in POINTS if n<16}
    items[16]=(paid[:16],dict(reference=g,**frozen))
    early,first=grade(items,goals)
    arms=dict(reference=g,**frozen,**{tag+'32':v for tag,v in cold.items()})
    late,last=grade({32:(paid,arms)},goals)
    scores=dict(early,**late)
    for n,cap in scores.items():
        for key,v in data[n]['exports'].items():
            check(cap[key+('32' if n=='32' else '')]['hash']==v)
        if n in r['cap']:
            for key,v in r['cap'][n]['exports'].items():
                check(cap[key+('32' if n=='32' else '')]['hash']==v)
    for key,z in early['16'].items():
        check(z==late['32'][key])
    check(early['16']['reference']['iid']==early['16']['reference']['equal']==512)
    for cap,suffix in [(early['16'],''),(late['32'],'32')]:
        check(cap['rolling'+suffix]==cap['replay'+suffix]==cap['restore'+suffix])
    return dict(group=h,kind=k,rivals=sha(r),policies=notes,goals=sha(goals),
           lock=lock,data=data,scores=scores,judge=[first,last],
           cpu=cpu()-start,wall=monotonic()-tick,peak=resource.getrusage(0).ru_maxrss,
           child=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)


def run(history):
    check(history in HISTORIES)
    bank,notes=models(history)
    for h in range(100+4*history,104+4*history):
        for k in host.KINDS:
            rival=opposition.read(h,k)
            p=TMP/f'held-{h}-{k}.json'
            if not p.exists():
                commit_once(p,canonical(unit(bank,notes,rival)))
            r=json.loads(p.read_bytes())
            check((r['group'],r['kind'],r['rivals'],r['policies'])==(h,k,sha(rival),notes))
            check(r['lock']==sha(r['data']['16']))
            print(history,h,k,round(r['cpu'],2),flush=True)


if __name__=='__main__':
    configure()
    for i in sys.argv[1:]:
        run(int(i))
