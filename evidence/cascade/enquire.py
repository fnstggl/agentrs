"""Post hoc conventional challenge on the exposed draws. No retuning or training."""
from collections import Counter
import json
from lab.graph import check,Program
from . import host
from .choose import sha
from .compile import encode,build
from .complete import compare,frozen
from .diagram.invert import enumerate_programs,separators,acquire,predict
from .report import read


def branch(bank,menu):
    probes,info=separators(bank)
    words=probes+menu
    pick,decisions=acquire(bank,words)
    x=words[pick]
    forecasts=[predict(p,x) for p in bank]
    data=dict(n=len(bank),support=sha(bank),proposals=sha(words),choice=pick,
        word=x,scores=decisions,diagnostics=info,forecasts=sha(forecasts))
    return dict(data,seal=sha(data)),forecasts


def cover(rows,options,ask):
    bank,stats=enumerate_programs(rows)
    check(bank and stats['complete'])
    records=[]
    for menu in options:
        receipt,pred=branch(bank,menu)
        records.append(receipt)
        x=receipt['word']
        y=ask(x)
        rows.append([x,y])
        bank=[g for g,z in zip(bank,pred) if [v+y[0] for v in z]==y[1:]]
        check(bank)
    fresh,cost=enumerate_programs(rows)
    check(fresh==bank and cost['complete'])
    return dict(initial=stats,commits=records,final=cost,fit=bank[0],rows=rows),bank


def unit(r):
    h=r['group']
    g,b=r['host'],r['head']
    start,fixed,menu,late=host.stimuli(h)
    def ask(x):
        return host.response(g,b,x)
    answer,bank=cover([[x,ask(x)] for x in start],menu,ask)
    selected=answer['fit']
    vm=Program.load(build(selected).dump())
    exact=sum(int([0]+vm.run(list(map(encode,x)))==host.response(g,0,x))
              for x in host.stream(h,'goals',128,12))
    # After commitment, test the full support, including alternatives given
    # positive weight by syntax averaging. No labels enter branch().
    check(g in bank)
    tests=[compare(frozen(g),frozen(p)) for p in bank]
    check(all(t['equal'] for t in tests) or any(t['witness'] for t in tests if not t['equal']))
    errors=[]
    for name,path in r['paths'].items():
        for key in ('frozen','rebuilt'):
            rival=path[key]['inverse']
            if not compare(frozen(g),frozen(rival))['equal']:
                probes,stat=separators([g,rival])
                check(probes and stat['classes']==2 and not stat['diagram_capped'])
                errors.append(dict(buyer=name,fit=key,miss=stat['terminal_loss'],
                    total=5**49,witness=probes[0],alone=stat))
    return dict(group=h,kind=r['kind'],session=answer,complete=exact,compatible=tests,errors=errors)


if __name__=='__main__':
    print(json.dumps([unit(r) for h in range(8) for r in read(h)],sort_keys=True,separators=(',',':')))
