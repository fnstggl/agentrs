"""Direct-first acquisition and conventional deployment replay on signed histories."""
from collections import Counter,defaultdict
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

from receiver.review import buy_check as cold, outcome_check as replay
from receiver.review.grade_check import KINDS, FILES, load
from receiver.review.preflight_check import sha, check, charges


N=cold.N
BUYER='approval'
EXTRA=['receiver/inquiry.py','receiver/approval_first.py','receiver/review/approval.py',
       'receiver/marginal.md']


def stamp(root,stage):
    folder=root/stage/BUYER
    source=load(folder/'key')
    home=Path(cold.__file__).resolve().parents[2]
    check(source=={f:sha((home/f).read_bytes()) for f in FILES+EXTRA},'source bytes')
    check({x.name for x in folder.glob('*.json')}=={f'{g}-{k}.json' for g in range(16) for k in KINDS},
          'case coverage')
    return sha(source)


class Reader:
    def __init__(self):
        self.r=cold.Survey()

    @lru_cache(None)
    def early(self,route,history):
        check(len(history)<=14 and all(0<=c<256 for c,_ in history),'early fork')
        keep=0 if route else cold.MASK
        for c,b in history:
            col=self.r.cols[c]
            keep&=col if b else ~col
        k=keep.bit_count()
        linear=not route and not any(b for _,b in history)
        each=k*N
        mass=2*each+N*N*(int(route)+2*int(linear))
        check(mass>0,'empty posterior')
        fields=dict(prior_units=mass,count=2*each,approvals=k,eligibilities=N if k else 0,
                    by_mode=[each,each],linear=linear,route=route,paid=2+len(history),
                    complete=True,rectangles=2 if k else 0)
        if len(history)==14:
            return fields
        options=sorted(set(range(256))-{c for c,_ in history})
        if route:
            # The earliest unused canonical action. Automatic p flips its zero.
            code=options[0]
            votes=mass*int(not ((cold.word(code)[0]>>2)&1))
            ranked=1
        else:
            votes_by_code={c:2*N*(keep&self.r.cols[c]).bit_count() for c in options}
            code=min(options,key=lambda c:abs(2*votes_by_code[c]-mass))
            votes=votes_by_code[code]
            ranked=len(options)
        h=sum(-p*math.log2(p) for p in (votes/mass,1-votes/mass) if p>0)
        fields.update(direct_only=True,action=code,one_units=votes,entropy_bits=h,
                      ranked_queries=ranked)
        return fields

    def replay(self,tape,locks,seen):
        x,y=replay.transcript(BUYER,tape,seen)
        sign=1-y[0]
        route=y[0]!=y[1]
        history=()
        checkpoints=[]
        balance=None
        for i in range(2,33):
            if i in (16,32):
                mass,_=self.r.condition(route,history,False)
                if i==16:
                    check(mass==self.early(route,history),'boundary diagram')
                check(mass['prior_units']==balance,'boundary count')
                for stat in locks[str(i)]['stats'].values():
                    cold.compare(stat,mass,sign,history)
                checkpoints.append((mass['approvals'],mass['count']))
            if i==32:
                break
            info=tape['events'][i]['stats']
            if i<16:
                expected=self.early(route,history)
            else:
                expected,_=self.r.condition(route,history,True)
                check('direct_only' not in info,'late restriction')
            cold.compare(info,expected,sign,history)
            if balance is not None:
                check(expected['prior_units']==balance,'posterior flow')
            c=expected['action']
            check(x[i]==cold.word(c),'adaptive optimum')
            bit=y[i]^sign
            balance=expected['one_units'] if bit else expected['prior_units']-expected['one_units']
            check(balance>0,'impossible reply')
            history+=((c,bit),)
        return x,y,checkpoints


def run(root):
    provenance=stamp(root,'buy')
    solver=Reader()
    histories,fits,cases={},{},{}
    receipts=[]
    structural={}
    bills={16:Counter(),32:Counter()}
    scores=defaultdict(lambda:[0]*len(KINDS))
    widths=Counter()
    reversals=Counter()
    trials=0
    for gid in range(16):
        for j,k in enumerate(KINDS):
            f=f'{gid}-{k}.json'
            data,bill=load(root/'buy'/BUYER/f)
            cold.timers(bill,True)
            x,y,pairs=solver.replay(data['tape'],data['locks'],histories)
            facts=replay.material(gid,k,(x,y))
            cases[gid,k]=replay.immutable(x),tuple(y),facts[0],facts[1]
            grade,separators=replay.deploy(x,y,data['locks'],facts,fits)
            widths.update(separators)
            receipts.append([gid,k,sha(data),sha(grade[16]),sha(grade[32])])
            if k in KINDS[3:]:
                structural[f'{gid}-{k}']=pairs
            for n in (16,32):
                bills[n].update(charges(x[:n]))
                replay.check_grade(grade[n],load(root/str(n)/BUYER/f)[0])
                for name,d in grade[n]['scores'].items():
                    trials+=1
                    for what in ('hits','short','full','focus'):
                        scores[f'{n}/{name}/{what}'][j]+=d[what]
                    if n==32 and name.endswith('-16'):
                        reversals[name]+=int(d['sign']!=grade[16]['scores'][name]['sign'])
    for n in ('16','32'):
        check(stamp(root,n)==provenance,'lock provenance')
    bounds=replay.collisions(cases)
    check(bounds['16']['pairs']==16 and trials==960,'approvals or deployments')
    return dict(stamp=provenance,content=sha(receipts),tapes=len(receipts),choices=30*len(receipts),
                unique_decisions=len(histories),grades=trials,unique_locks=len(fits),order=KINDS,
                bills=bills,structural=structural,collisions=bounds,sign_changes=reversals,
                scores=scores,separators=widths)


if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),sort_keys=True,separators=(',',':')))
