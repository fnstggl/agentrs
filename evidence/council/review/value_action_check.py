"""Replay all second-revision purchases and reply substitutions in place."""
import argparse
from collections import Counter
import json
from pathlib import Path

from council.review import pilot_source as s,pilot_orders as history
if __package__:
    from . import value_action_math as math
else:
    import value_action_math as math


def setup_cost(folder,name):
    fee=json.loads((folder/(name+'-setup.json')).read_bytes())
    s.check(len(fee)>0,'charged setup')
    return dict(times=history.timing(fee),attempts=len(fee),lock=s.digest(fee))


def summarize(counter,order,item,diag):
    values=item['utility']
    picked=item['chosen']
    words=item['words']
    order[picked]+=1
    counter.update(diag)
    counter.update(decisions=1,forecast_bits=0 if item['forecast'] is None else 48,
                   repeated=int(len(set(map(tuple,words)))<6),
                   utility_tie=int(values.count(max(values))>1))


def reflect(base,changed):
    a,b=base['chosen'],changed['chosen']
    ranks=lambda d:sorted(range(6),key=lambda i:-d['utility'][i])
    return dict(count=1,menu=int(base['words']!=changed['words']),
                index=int(a!=b),word=int(base['words'][a]!=changed['words'][b]),
                rank=int(ranks(base)!=ranks(changed)),
                utility=int(base['utility']!=changed['utility']),
                mode=int(base['mode']!=changed['mode']))


def interventions(model,word,reply,other,item,plan,stored):
    i=len(word)
    rivals={'withheld':reply[:2], 'exchange':reply[:2]+other['y'][2:i],
            'repeat':[reply[j%2] for j in range(i)]}
    s.check(set(stored)==set(rivals),'controls')
    for tag,c in rivals.items():
        now,_=math.decision('two',model,word,c,plan,exposed=len(c))
        chosen=now['chosen']
        s.same(stored[tag],dict(word=now['words'][chosen],chosen=chosen,
                utility=now['utility'],key=s.digest(now)),('control',tag,i))
        if i==2:
            s.same(item,now,'first decision untouched')
        yield tag,reflect(item,now)


def verify_event(prefix,reply,word,item,data):
    s.same(item,data['work'],'full pre-answer trace')
    s.check(word==item['words'][item['chosen']],'chosen next word')
    s.check(data['before']==s.digest([prefix,reply,word,item]),'pre-answer lock')


def audit(folder,name,table):
    stage='tapes-'+name
    tapes=s.read(folder,stage)
    special=name=='two'
    controls=s.read(folder,'actioncheck') if special else None
    prices=Counter()
    counts=[Counter(),Counter()]
    indices=[[0]*6 for _ in counts]
    switches={u:[Counter(),Counter()] for u in ('withheld','exchange','repeat')}
    first={}
    paths={}
    orders=[]
    reference=None
    observed=Counter()
    for (g,k),t in tapes.items():
        history.verify(t)
        x,y=t['x'],t['y']
        s.check(len(t['log'])==30,'all decision records')
        s.check(history.eligible(t['cost'],10),'purchase eligibility')
        prices.update(t['prices']['32'])
        if special:
            tested=controls[g,k]
            other=tapes[s.GROUPS[(s.GROUPS.index(g)+1)%len(s.GROUPS)],k]
            s.check(tested['source']==other['sha'] and tested['sha']==t['sha'] and
                    len(tested['controls'])==30,'control lock')
        if name=='exposure':
            s.check(paths.setdefault(g,x)==x,'response-independent within group')
            observed[g]+=1
        if name=='zero':
            positions=[d['work']['chosen'] for d in t['log']]
            reference=positions if reference is None else reference
            s.check(positions==reference,'uniform menu positions')
        replay=[]
        alters=set()
        for i,plan in enumerate(math.fixed(),2):
            bucket=int(i>=16)
            attempt=t['log'][i-2]
            replies=None if name=='exposure' else y[:i]
            item,diag=math.decision(name,table[g],x[:i],replies,plan,diagnose=True)
            try:
                verify_event(x[:i],y[:i],x[i],item,attempt)
            except ValueError as error:
                raise ValueError((name,g,k,i,str(error))) from error
            summarize(counts[bucket],indices[bucket],item,diag)
            if diag.get('word_delta'):
                alters.add(bucket)
                first.setdefault('summation',[g,k,i])
            if special:
                replay.append(dict(before=s.digest([x[:i],y[:i],x[i],item]),work=item))
                for tag,stats in interventions(table[g],x[:i],y[:i],other,item,plan,
                                                tested['controls'][i-2]):
                    switches[tag][bucket].update(stats)
                    if stats['word']:
                        first.setdefault(tag,[g,k,i])
        for b in alters:
            counts[b]['cases_with_word_delta']+=1
        if special:
            fresh=dict(x=x,y=y,log=replay,sha=s.digest([x,y]),
                      prices={str(n):history.tariff(n) for n in (16,32)})
            s.check(tested['replay']==s.digest(fresh),'reset execution')
        orders.append(x)
    result=dict(tapes=s.digest(list(tapes.values())),cases=len(tapes),setup=setup_cost(folder,stage),
                cost=history.timing(t['cost'] for t in tapes.values()),prices=prices,
                early=counts[0],late=counts[1],picks=indices,first=first,
                distinct_orders=len(set(map(s.digest,orders))))
    if name=='exposure':
        s.check(len(paths)==8 and set(observed.values())=={5},'blind groups')
    if special:
        result['checks']=dict(lock=s.digest(list(controls.values())),
                 setup=setup_cost(folder,'actioncheck'),controls=switches,
                 replays=history.timing(v['fee'] for v in controls.values()),
                 substitutions=history.timing(v['cost'] for v in controls.values()))
    return result


def run(folder,methods):
    table,source=math.models(folder)
    return dict(source=source,methods={k:audit(folder,k,table) for k in methods})


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,default=Path('council'))
    parser.add_argument('names',nargs='*')
    args=parser.parse_args()
    print(s.canonical(run(args.root,args.names or math.METHODS)).decode())
