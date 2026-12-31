"""One new paid recipient, both matched and misleading donors on the same tape."""
import sys
from .acquire import ROOT,CACHE,read,measure
from . import host,pooled,reuse
from work.route import canonical,commit_once,require
import gzip
import json


def relabel(word,r):
    return [[(op[0]+r)%4]+([(op[1]+r)%4,op[2]] if len(op)==3 else op[1:]) for op in word]


def buy(ask):
    p = pooled.Posterior()
    x,y,events = [],[],[]
    for n in range(8):
        w,info = (pooled.FIRST[n],{}) if n<2 else pooled.select_probe(p,x,y)
        events.append(info)
        reply = ask(w)
        x.append(w)
        y.append(reply)
        p.update(pooled.form(w),reply)
    return dict(x=x,y=y,events=events,prices=host.charges(x))


def unit(index,k,senders):
    g = 98010+index
    shift = 1+index%3
    donor = 96100+index
    kind,rule,_ = host.source(g,k)
    spec = (kind,rule,1-host.source(donor,k)[2])
    field = host.port(spec,g)
    tape,price = measure(buy,lambda w:field(relabel(w,shift)))
    inputs,fitcost = measure(reuse.receiver_inputs,tape['x'],tape['y'])
    cohort = {}
    for other in host.KINDS[3:]:
        packet = senders[donor,other]
        arms = {}
        for arm in reuse.ARMS:
            payload = reuse.send(packet,arm)
            result,cost = measure(reuse.attach,payload,inputs)
            arms[arm] = dict(result,cost=cost)
        require(arms['none']['raw']==arms['deleted']['raw'] and
                arms['intact']['raw']==arms['restored']['raw'],'deletion')
        cohort['related' if other==k else 'misleading'] = dict(donor=other,arms=arms)
    return dict(g=g,k=k,rotation=shift,source=donor,price=price,fitcost=fitcost,
                tape=tape,mass=inputs[0],cohort=cohort)


def main():
    packets = {}
    inventory = []
    for t in read('emitted','delayed'):
        if t['k'] not in host.KINDS[3:]:
            continue
        cap = t['caps']['16']
        p,cost = measure(reuse.extract,cap['raw']['live'],cap['coeff']['live'])
        packets[t['g'],t['k']] = p
        inventory.append(dict(g=t['g'],k=t['k'],packet=p,cost=cost))
    dest = ROOT/'fragments.json.gz'
    if not dest.is_file():
        commit_once(dest,gzip.compress(canonical(inventory),mtime=0))
    rows = []
    for i in range(8):
        for k in host.KINDS[3:]:
            path = CACHE/f'recipient-{i}-{k}.json'
            if not path.is_file():
                commit_once(path,canonical(unit(i,k,packets)))
            rows.append(json.loads(path.read_bytes()))
        require(rows[-1]['tape']['y'][:2]==rows[-2]['tape']['y'][:2],'twins')
        print(i,flush=True)
    commit_once(ROOT/'recipients.json.gz',gzip.compress(canonical(rows),compresslevel=9,mtime=0))


if __name__=='__main__':
    main()
