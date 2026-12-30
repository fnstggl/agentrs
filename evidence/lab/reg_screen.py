"""Direct execution on public synthetic devices. No gate promotion from this screen."""
from time import process_time_ns
from random import Random
from collections import Counter
from .graph import Program
from .reg_controls import bank,markov,last
from .registers import BASE,refit,states,acquire,search,export
from .worlds.registers import make
import sys,json


def trial(k,kind):
    start=process_time_ns()
    host=make(k,kind)
    def words(where,n,m):
        r=Random(f'{k}/{where}')
        return [[r.randrange(16) for _ in range(m)] for _ in range(n)]
    def measure(W):
        return [[w,host(w)] for w in W]
    prefix=measure(words('start',8,8))
    pool,receipts,extra,acquisition=acquire(prefix,host,k)
    passive=measure(words('passive',8,10)[len(extra):])
    groups=[prefix,extra+passive]
    bill=dict(acquisition=acquisition)
    def pick(name,pop,blocks,rounds,one=False):
        count=Counter()
        result=search(pop,blocks,f'{k}/final',rounds,count,one=one)[0]
        bill[name]=dict(count)
        return result[0]
    live=pick('live',pool,groups,5)
    cold=pick('cold',[BASE,()],groups,25)
    strong=pick('twice',[BASE,()],groups,50)
    fixed=pick('one',[BASE,()],groups,25,one=True)
    bankbill=Counter()
    library=bank(groups,bankbill)
    bill['library']=dict(bankbill)
    edge=None
    # Erase just one specific nontrivial binding and restore.
    broken=[list(a) for a in live]
    if live and live!=BASE:
        i,j=next((i,j) for i,m in enumerate(live) for j,x in enumerate(m) if x in (1,3))
        edge=[i,j,broken[i][j]]
        broken[i][j]=0
    restored=[m.copy() for m in broken]
    if edge:
        restored[i][j]=edge[2]
    assert restored==list(map(list,live))
    arms=dict(live=live,cold=cold,twice=strong,fixed=fixed,base=BASE,cut=broken,restored=restored,library=library)
    data=prefix+extra+passive
    lock=json.dumps(live)
    late=measure(words('late',16,12))
    revised=pick('restart32',[BASE,()],groups+[late],25)
    assert lock==json.dumps(live)
    tables={str(len(d)):markov(d) for d in (data,data+late)}
    Q=measure(words('heldout',256,15))
    programs={}
    def grade(g,d,save=False):
        labels=refit(g,d)
        raw=export(g,labels)
        if save:
            programs[str(len(d))]=raw
        pred=Program.load(raw)
        hits=0
        for w,y in Q:
            if save:
                z=pred.run(w)
                assert z==[labels[s] for s in states(g,w)]
                hits+=z[-1]==y[-1]
            else:
                hits+=labels[list(states(g,w))[-1]]==y[-1]
        return hits/len(Q)
    scores={str(len(d)):{a:grade(g,d,a=='live') for a,g in arms.items()} for d in (data,data+late)}
    for n,table in tables.items():
        scores[n]['markov']=sum(last(table,w)==y[-1] for w,y in Q)/len(Q)
    return dict(k=k,kind=kind,edge=edge,tables=tables,graphs=arms,programs=programs,data=data+late,events=receipts,
                scores=scores,bill=bill,restart32=dict(graph=revised,score=grade(revised,data+late)),
                cpu_ns=process_time_ns()-start)


if __name__=='__main__':
    k=int(sys.argv[1])
    with open(sys.argv[2],'x') as out:
        for kind in ('queue','counter','keep','relabel'):
            print(json.dumps(trial(k,kind),separators=(',',':')),file=out,flush=True)
