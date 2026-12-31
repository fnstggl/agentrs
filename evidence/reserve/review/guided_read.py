"""Deployment audit for proposals on previously purchased reservation histories."""
import argparse
from collections import Counter,defaultdict
import itertools
from pathlib import Path
import sys

from reserve.review import bench_check as c,bench_search as search
if __package__:
    from . import guided_bank as bank
else:
    import guided_bank as bank
r,h,check=c.r,c.h,c.check
BUYERS=(*r.FIXED,'rival','mix','atlas')
MODES=('real','flat','zero','scrambled','initial','random','fresh')
DEFAULT=h.model('single',[[i%10] for i in range(24)])


def work(mode,log,x,y,models,prices):
    stat=log['search']
    expected=[.9,1,44,80,6] if mode=='fresh' else [0. if mode=='flat' else .45,0,20,64,5]
    r.same(log['settings'],expected,'solver treatment')
    _,_,paths,passes,flips=expected
    stats=Counter(calls=1,candidates=len(models),ranked=1,
                  retained_zero=int(prices[0,0]==0),all_fits=log['fits'],caps=stat['caps'],
                  fallback=log['fallback'],moves=log['moves'],different=log['different'],
                  coupled=log['trials'],rejected=log['invalid'],accepted=stat['accepted'],
                  charged_slots=stat['slots'],proxy=stat['goal_frames'],paid=stat['fit_frames'],
                  terms=stat['scored_ranks'],contractions=stat['coordinates_ranks'])
    target=b''.join(h.display(row,y[0][0]) for row in y)
    modulo=int(h.evaluate(x,DEFAULT)==target)
    check(log['modulo']==modulo and (not modulo or models[0]==DEFAULT),'public assignment priority')
    check(len(models)==min(72,log['fits']) and prices[0,0]==log['best'] and
          all((t==0)==(u==0) for t,u in prices),'retention and agreement')
    check(0<=log['different']<=log['moves']==stat['coordinates']==24*stat['sweeps'] and
          stat['slots']==22*log['moves'] and 0<=stat['relocations']<=log['moves'] and
          stat['accepted']<=stat['mutations']==log['trials']-log['invalid'] and
          0<=log['invalid']<=log['trials']==flips*stat['sweeps'],'move counts')
    check(not stat['menu_words'] and not stat['menu_frames'] and
          stat['goal_frames']==(0 if modulo or len(models)==1 else 4608*len(models)) and
          stat['fit_frames']==(1+log['fits']+log['fallback'])*14*len(x),'paid and proxy counts')
    check(0<=stat['leaves']<=128 and 0<=stat['coloring']+stat['equality_nodes']<=20000 and
          stat['caps']==int(stat['coloring']+stat['equality_nodes']==20000),'coloring cap')
    if mode=='flat':
        check(not log['different'] and not log['largest'],'flat guidance')
    if not stat['paths']:
        check(not stat['sweeps'] and not stat['problems'] and models[0][0]=='single' and
              stat['scored_ranks']==stat['coordinates_ranks']==0,'singleton search')
    else:
        data=search.observations(x,y)
        terms=[search.forms(data,9 if m=='reserve' else 10) for m in search.eligible_modes(data)]
        check(stat['paths']==paths*len(terms) and stat['problems']==sum(k for k,_ in terms),
              'eligible searches')
        lengths=[paths*passes-(passes//3)*short for short in range(paths//3+1)]
        check(any(sum(total)==stat['sweeps'] and
                  sum(j*m for j,(_,m) in zip(total,terms))==stat['coordinates_ranks']
                  for total in itertools.product(lengths,repeat=len(terms))),'compressed rank work')
        extra=stat['scored_ranks']-2*paths*stat['problems']
        low,high=min(terms)[0],max(terms)[0]
        check(stat['mutations']*low<=extra<=stat['mutations']*high and
              (low==high or (extra-stat['mutations']*low)%(high-low)==0),'coupled work')
    return stats


def select(weights,g,mode,t,n,log):
    x,y=t['x'][:n],t['y'][:n]
    check(log['prefix']==r.digest([x,y]),'paid-only prefix')
    models,prices=bank.programs(log['bank'])
    paid,values=bank.run(models,x,y)
    check((values==prices).all(),'bank deficit and bit count')
    stats=work(mode,log,x,y,models,prices)
    main=bank.main_choice(models,values[:,0],log['modulo'])
    guide=bank.guide(weights,g,mode,x,y,log)
    alt=log['alt']
    check(type(alt) is int and 0<=alt<len(models) and values[alt,0]==values[0,0],
          'alternative member')
    if guide is not None:
        check(alt==bank.alt_choice(models,values[:,0],log['modulo'],guide),'forecast ranking')
        stats.update(guide=1)
    check(log['main']==main,'proxy medoid')
    for index in {0,main,alt}:
        check(h.evaluate(x,models[index])==paid[index].tobytes(),'selected Hall replay')
    stats.update(medoid_nonfirst=int(main!=0),rerank_diff=int(alt!=main))
    return models[main],models[alt],stats


def baseline(root,buyer,tapes,held):
    tables=[r.read(root,a+'-'+buyer) for a in ('base','checks','fit')]
    units={}
    for key,t in tapes.items():
        check(all(t['sha']==z[key]['sha'] for z in tables),'baseline tape')
        units[key]={'start':c.deploy(key,t,held[key],tables[0][key]['arms']['start'],
                                    tables[1][key]['arms']['start'],'start')[0]}
    return units,tables[-1]


def one(root,weights,held,tapes,original,units,mode,buyer,seen,prior):
    tag=mode+'-'+buyer
    fits,grades=[r.read(root,a+tag) for a in ('','go-')]
    events=Counter()
    charges=defaultdict(list)
    methods=[mode]+([mode+'-rank'] if mode in ('real','flat') else [])
    names={m+s for m in methods for s in ('','-cold')}
    for key,t in tapes.items():
        fit=fits[key]
        arms,report=fit['arms'],grades[key]['arms']
        check(set(report)==set(arms)==names and fit['sha']==grades[key]['sha']==t['sha'] and
              set(fit['log'])=={'16','32'},'history and arm coverage')
        for n,suffix in ((16,''),(32,'-cold')):
            log=fit['log'][str(n)]
            first,second,bill=select(weights,key[0],mode,t,n,log)
            events.update(bill)
            if mode in ('real','flat','fresh'):
                val=(log['prior'],log['logits'],log['guide'])
                check(prior.setdefault((key,n),val)==val,'common learned table')
            cost=arms[mode+suffix]['fit']
            charges['fit'].append(cost)
            if mode=='flat':
                cold=original[key]['arms']['rival'+suffix]
                check(cold['raw']==arms[mode+suffix]['raw'],'flat program identity')
                old=cold['work']
                for item in ('fits','modulo','fallback','search','best'):
                    r.same(log[item],old[item],'flat charge and best')
                check(log['main']==old['choice_index'],'flat index')
                events['flat_identity']+=1
            locked=[]
            for i,m in enumerate(methods):
                name=m+suffix
                program=arms[name]
                r.same(program['fit'],cost,'shared fit')
                check(c.vm.released(program['kind'],program['jobs'])==(first,second)[i],
                      'winner binding')
                c.charge(program)
                scores,_,_=c.deploy(key,t,held[key],program,report[name],name)
                units[key][name]=scores
                charges['emit'].append(program['emission'])
                charges['path'].append(program['cost'])
                charges['judge'].extend(v['cost'] for v in report[name].values())
                events.update(graphs=1,grades=len(scores),paid_grades=sum(14*int(k) for k in scores),
                              goal_grades=3072*len(scores),invalid=sum(not s['passed'] for s in scores.values()))
                locked.append(program['raw'])
            # The checkpoint and mode may change across histories even on matching data.
            sig=mode,log['prefix'],log['prior']
            digest=r.digest([log,locked])
            check(seen.setdefault(sig,digest)==digest,'same inputs and checkpoint')
    return dict(fit=r.digest(list(fits.values())),grade=r.digest(list(grades.values())),counts=events,
                meters={k:r.timing(v) for k,v in charges.items()})


def summary(units):
    groups=c.group(units)
    reduced={}
    for kind,table in groups.items():
        rows={}
        for name,values in table.items():
            if name.endswith('-cold'):
                continue
            cold=table.get(name+'-cold',values)
            for metric in ('q','equivalent','consistent'):
                rows.setdefault(name,{})[metric]=[values['16'][metric],values['32'][metric],cold['32'][metric]]
        reduced[kind]=rows
    return reduced


def paired(all_units,modes):
    if 'flat' not in modes or 'real' not in modes:
        return {}
    results={}
    for kind in ('Reserve','Fill'):
        by_mode={}
        for method in ('real','real-rank','flat-rank','zero','scrambled','initial','random','fresh'):
            if method.split('-')[0] not in modes:
                continue
            by_mode[method]={}
            for name,field,n in [('freeze','','16'),('refit','','32'),('cold','-cold','32')]:
                rows=[]
                for units in all_units:
                    rows.append([int(round(3072*(units[g,kind][method+field][n]['q']-
                                           units[g,kind]['flat'+field][n]['q']))) for g in h.GROUPS])
                flat=[x for v in rows for x in v]
                by_mode[method][name]=dict(sum=sum(flat),win=sum(t>0 for t in flat),
                        loss=sum(t<0 for t in flat),by_history=list(map(sum,zip(*rows))))
        results[kind]=by_mode
    return results


def audit(root,cache,buyers,modes):
    held,ledger=r.cases(root)
    weights=bank.states(root,cache)
    bought={}
    people=[]
    seen={}
    counts=Counter()
    for buyer in buyers:
        tapes,meta=r.tapes(root,buyer)
        units,original=baseline(root,buyer,tapes,held)
        tables={}
        prior={}
        for mode in modes:
            item=one(root,weights,held,tapes,original,units,mode,buyer,seen,prior)
            tables[mode]=item
            counts.update(item['counts'])
        people.append(units)
        bought[buyer]=dict(data=meta['sha'],units=r.digest(list(units.values())),
                          tables=tables,summary=summary(units))
        print('verified',buyer,file=sys.stderr,flush=True)
    return dict(goals=ledger['sha'],counts=counts,numeric=cache is not None,
                same_prefix_keys=len(seen),buyers=bought,paired=paired(people,modes))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--frozen',type=Path)
    parser.add_argument('--buyers',nargs='+',choices=BUYERS,default=BUYERS)
    parser.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    opt=parser.parse_args()
    print(r.canonical(audit(Path('reserve'),opt.frozen,opt.buyers,opt.modes)).decode())
