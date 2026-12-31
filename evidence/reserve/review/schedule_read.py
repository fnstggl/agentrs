"""Post-purchase review of four learned inquiry schedules."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import sys

from reserve.review import (bench_check as c,bench_ambiguity as ambiguity,bench_search as search,
                            guided_read as guided,switch_check as switches)
if __package__:
    from . import schedule_coverage as coverage
else:
    import schedule_coverage as coverage
r,h,check=c.r,c.h,c.check
BUYERS=('two','one','blind','shuffle')
INITIAL=[1,1,2,2,3,3,4,4,5,6,7,8,9,10]
PHASES={'base':('checks','start','oracle'),'fit':('grade','rival','first'),
        'deep':('longer','deep','best'),'atlas':('mapped','atlas','direct')}


def histories(root,name):
    data=r.read(root,'tapes-'+name)
    fees=Counter()
    seen,prior={},{}
    totals=Counter()
    for key,t in data.items():
        g,k=key
        r.history(t,name,seen.setdefault(g,{}))
        fees.update(t['prices']['32'])
        check(t['x'][2]==INITIAL and not t['log'][2]['work'],'third word')
        for item in t['log'][3:]:
            w=item['work']
            check(prior.setdefault(g,w['prior'])==w['prior'],'history weight')
            ids=w['values'] if name=='blind' else w['scores'][name]
            check(w['offered']==(4 if name=='blind' else 132) and
                  w['index']==ids.index(max(ids)),'reported preference')
        totals.update(cases=1,sessions=len(t['x']),invalid=int(not r.eligible(t['cost'],10)))
    for g in h.GROUPS:
        reserve,fill=[data[g,k] for k in coverage.STRUCTURAL]
        check(reserve['x'][:3]==fill['x'][:3] and reserve['y'][:2]==fill['y'][:2] and
              reserve['y'][2][1]!=fill['y'][2][1],'earliest physical separation')
    return data,dict(data=r.digest(list(data.values())),fees=fees,counts=totals,
                      timing=r.timing(v['cost'] for v in data.values()))


def physical(root,name,stage,tapes,held,units,original,seen):
    grades,main,extra=PHASES[stage]
    fits,scored=[r.read(root,p+'-'+name) for p in (stage,grades)]
    tags={main,extra} if stage=='base' else {main,extra,main+'-cold',extra+'-cold'}
    work=Counter()
    charges=[]
    for key,t in tapes.items():
        fit,grade=fits[key],scored[key]
        check(fit['sha']==grade['sha']==t['sha'] and
              set(fit['arms'])==set(grade['arms'])==tags,'purchased evidence')
        for tag,choice in fit['arms'].items():
            if stage!='base':
                n=32 if tag.endswith('-cold') else 16
                suffix='-cold' if n==32 else ''
                w=choice['work']
                c.charge(choice)
                if tag==main+suffix:
                    if stage!='atlas':
                        m=c.vm.released(choice['kind'],choice['jobs'])
                        calls=search.calls(t,n,w,False,m,stage=='deep')
                        work.update(calls)
                else:
                    selected=fit['arms'][main+suffix]
                    r.same([w,choice['fit']],[selected['work'],selected['fit']],'same search')
                    r.same(w['first'],dict(kind=choice['kind'],jobs=choice['jobs']),'first solution')
                if stage=='atlas':
                    rival='rival' if tag==main+suffix else 'first'
                    old=original[key]['arms'][rival+suffix]
                    check('atlas' not in w and choice['raw']==old['raw'],'ordinary fallback')
                    work['identical']+=1
                signature=r.digest([tag,t['x'][:n],t['y'][:n]])
                check(seen.setdefault(signature,choice['raw'])==choice['raw'],'same prefix')
            prices,_,_=c.deploy(key,t,held[key],choice,grade['arms'][tag],tag)
            units[key][tag]=prices
            charges.append(choice['cost'])
            work.update(graphs=1,grades=len(prices),invalid=sum(not s['passed'] for s in prices.values()))
    return dict(fit=r.digest(list(fits.values())),grade=r.digest(list(scored.values())),
                work=work,meter=r.timing(charges))


def local(root,name,tapes,held):
    rows=r.read(root,'local-'+name)
    details=[]
    totals={k:{n:Counter() for n in ('16','32')} for k in coverage.STRUCTURAL}
    for key,t in tapes.items():
        check(rows[key]['sha']==t['sha'],'model neighborhood')
        if key[1] not in totals:
            continue
        case=ambiguity.evaluate(key,t,held[key],rows[key])
        details.append(case)
        for n,trial in case['counts'].items():
            for rec in trial.values():
                totals[key[1]][n].update(rec)
    return dict(data=r.digest(list(rows.values())),totals=totals,detail=r.digest(details))


class Readback:
    """Bind each graded arm to the verified common paid tape."""
    def __init__(self,root,cache,buyers):
        self.root=root
        self.held,self.goals=r.cases(root)
        self.weights=guided.bank.states(root,cache)
        self.available=cache is not None
        self.raw={}
        self.cases={}
        self.data={}
        self.original={}
        self.guide={b:{} for b in buyers}
        self.seen=[{} for _ in range(3)]
        self.comparisons=defaultdict(list)
        for name in buyers:
            tapes,tally=histories(root,name)
            self.data[name]=tapes
            self.raw[name]=dict(tape=tally,standard={},tables={},blocks={},gaps={})
            self.cases[name]={key:{} for key in tapes}
            self.original[name]=r.read(root,'fit-'+name)

    def base(self,name):
        unit=self.raw[name]
        for stage in PHASES:
            unit['standard'][stage]=physical(self.root,name,stage,self.data[name],self.held,
                    self.cases[name],self.original[name],self.seen[0])
        unit['local']=local(self.root,name,self.data[name],self.held)

    def proposals(self,name,mode):
        case=self.raw[name]
        if mode in guided.MODES:
            case['tables'][mode]=guided.one(self.root,self.weights,self.held,self.data[name],
                    self.original[name],self.cases[name],mode,name,self.seen[1],self.guide[name])
        else:
            case['blocks'][mode]=switches.method(self.root,name,mode,self.data[name],self.held,
                    {'buyers':self.raw},self.cases[name],self.comparisons,self.seen[2])
        if mode not in ('real','flat'):
            self.ceiling(name,mode)

    def ceiling(self,name,mode):
        self.raw[name]['gaps'][mode]=coverage.buyer(self.root,name,mode,self.data[name],
            self.held,support=mode in ('real','flat'))

    def result(self):
        keys=Counter()
        out={}
        for name,d in self.raw.items():
            check(set(d['standard'])==set(PHASES) and set(d['tables'])==set(guided.MODES)
                  and set(d['blocks'])==set(switches.oracle.SOURCE)
                  and set(d['gaps'])==set(guided.MODES)|set(switches.oracle.SOURCE),'all treatments')
            modelset=self.cases[name]
            n=Counter()
            clocks=[]
            for v in d['standard'].values():
                n.update(v['work'])
                clocks.append(v['meter'])
            for v in d['tables'].values():
                n.update(v['counts'])
                clocks.append(v['meters']['path'])
            for v in d['blocks'].values():
                for w in v['counts'].values():
                    n.update(w)
                clocks.append(v['meter']['cost'])
            counts={k:n[k] for k in ('graphs','grades','invalid','flat_identity','identical')}
            counts.update(purchase_failures=d['tape']['counts']['invalid'],
                          entries=n['retained']+n['candidates'])
            keys.update(counts)
            check(counts['graphs']==1600 and counts['grades']==2440,'deployment count')
            hardware={k:max(v[k] for v in clocks) for k in ('peak_cpu','peak_kib')}
            cash={k:v['meters']['path']['cpu'] for k,v in d['tables'].items()}
            cash.update({k:v['meter']['cost']['cpu'] for k,v in d['blocks'].items()})
            cash.update({k:v['meter']['cpu'] for k,v in d['standard'].items()})
            summary=guided.summary(modelset)
            gap={}
            for method,row in d['gaps'].items():
                metrics={}
                for law,table in row['summary'].items():
                    metrics[law]=[ [table[cap][label] for label in
                       ('entries','reachable','chosen_exact','selected','same_deficit','any','acceptable')]
                       for cap in coverage.CAPS]
                gap[method]=dict(metrics=metrics,sha=row['sha'])
            out[name]=dict(tape=d['tape'],archives=r.digest(d),local=d['local'],workspace=hardware,
                  cpu=cash,counts=counts,units=r.digest(list(modelset.values())),summary=summary,
                  coverage=gap)
        return dict(numeric=self.available,goals=self.goals['sha'],buyers=out,counts=keys,
                    identities=list(map(len,self.seen)))


def audit(root,cache,names):
    audit=Readback(root,cache,names)
    for name in names:
        audit.base(name)
        for mode in (*guided.MODES,*switches.oracle.SOURCE):
            audit.proposals(name,mode)
        for mode in ('real','flat'):
            audit.ceiling(name,mode)
        print('verified',name,file=sys.stderr,flush=True)
    return audit.result()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--frozen',type=Path)
    ap.add_argument('--buyers',nargs='+',choices=BUYERS,default=BUYERS)
    args=ap.parse_args()
    print(r.canonical(audit(Path('reserve'),args.frozen,args.buyers)).decode())
