"""Run the cold pair challenge on the 40 public cases and verify execution."""
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
import numpy as np
from coating import host
from lab import coating
if __package__:
    from . import pair_buyer as buyer
else:
    import pair_buyer as buyer


def check(test):
    if not test:
        raise ValueError('inconsistent pair trial')


def digest(v):
    return sha256(v if type(v) is bytes else json.dumps(v,separators=(',',':')).encode()).hexdigest()


def calibration_proof():
    def delta(a,d):
        return buyer.width(a,0,17+d)-buyer.width(a,0,17)
    # Fixed 17- and 102-unit increments used in the other branches.
    for d in (17,85):
        check(len({delta(a,d) for a in range(9,24)})==15)
    matched = 0
    for a,b in combinations(range(9,24),2):
        for u in range(1,18):
            for v in range(1,18):
                if delta(a,u)==delta(b,v):
                    check(u>v or u==v<=11)
                    matched += 1
    return dict(scale_pairs=105,coincident_increments=matched,sum=64*17-17**2,upper_if_equal=63*11)


def trial(key,kind):
    truth = host.source(key,kind)
    oracle = host.port(truth)
    paid = []
    def call(word):
        check(len(paid)<32)
        paid.append(word.copy())
        return oracle(word)
    inferred,tape = buyer.run(call)
    check(inferred is not None and len(paid)==32 and paid==tape['x'] and paid[:2]==[[0],[0,0]])
    check(truth[0]==inferred[0] and truth[2:]==inferred[2:])
    table = buyer.shifts(sum(1<<t for t in inferred[1]))
    if kind in ('Single','Double'):
        check(sum(1<<t for t in truth[1]) in table)
        check(tape['survivors'][-1]==1)
        # Check every retained scale and mask against all purchased pair probes.
        for a,b,h in tape['support']:
            other = (kind,buyer.positions(int(h,16)),a,b,inferred[-1])
            check([host.detail(other,w)[1] for w in paid[:27]]==tape['y'][:27])
    # Only after selection, compile and grade against fresh goals.
    vm = coating.build(kind,inferred[1])
    raw = vm.dump()
    tables = [len(node[-1]) for node in vm.ops if node[0]=='gather']
    charge = len(vm.ops)+sum(tables)+sum(n[-1] for n in vm.ops if n[0]=='repeat')
    resources = dict(nodes=len(vm.ops),cells=len(vm.initial),charge=charge,
                     largest=max(tables,default=0),size=len(raw),sha=digest(raw.encode()))
    check(charge<=65536 and max(tables,default=0)<=16384)
    goals = host.goals(key)
    lines = paid+goals
    mm,targets = zip(*(host.detail(truth,w) for w in lines))
    counts = coating.counts(raw,lines)
    check(counts.tolist()==list(mm)==[buyer.amount(kind,table,w) for w in lines])
    check([vm.run(w)[-1] for w in lines]==counts.tolist())
    check(tape['y']==list(targets[:32]))
    coefficients = coating.fit(counts[:32],tape['y'])
    sign = 1 if sum(tape['y'])>=0 else -1
    outputs = coating.predict(counts[32:],coefficients,sign)
    errors = np.abs(outputs-np.asarray(targets[32:]))
    grade = dict(hits=int((errors<=1).sum()),exact=int((errors==0).sum()),absolute=int(errors.sum()),
                 worst=int(errors.max()),prediction=digest(outputs.tolist()),target=digest(targets[32:]))
    bound = tape['calibration']
    check(bound['upper_numerator']<bound['upper_denominator'] and grade['hits']==128)
    for m in range(bound['range'][0],bound['range'][1]+1):
        actual = truth[3]+truth[2]*m/8
        check(abs(coefficients[0]+coefficients[1]*m-actual)<=
              bound['upper_numerator']/bound['upper_denominator']+1.e-9)
    return dict(kind=kind,key=key,spec=inferred,tape=tape,charges=host.charges(paid),
                graph=resources,score=grade)


def run():
    rows = []
    summary = {}
    for t in host.KINDS:
        records = [trial(g,t) for g in range(71500,71508)]
        rows.extend(records)
        work = Counter()
        for v in records:
            work.update(v['charges'])
            work.update(v['tape']['work'])
            for job in v['tape'].get('inversions',[]):
                work.update({k:job[k] for k in buyer.COUNTERS})
        summary[t] = dict(work=work,hits=sum(z['score']['hits'] for z in records),
                          exact=sum(z['score']['exact'] for z in records),
                          absolute=sum(z['score']['absolute'] for z in records),
                          identified=[z['tape']['identified'] for z in records],
                          support27=[len(z['tape'].get('support',[])) for z in records])
    return dict(scales=calibration_proof(),summary=summary,rows=rows)


if __name__=='__main__':
    print(json.dumps(run(),separators=(',',':'),sort_keys=True))
