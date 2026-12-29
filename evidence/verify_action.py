"""Rebuild first measurements, scores and training from scratch. Tests seeded errors."""
from action_train import train, worlds, ORIGIN
from audit_action import BASE, BUYERS, read, analyze, copy, json, np
from statistics import mean
import time


def checks(data,summary):
    assert len(data)==20
    raw={k:[] for k in BUYERS}
    raw['random']=[]
    actual=0
    for i,h in enumerate(data):
        targets=worlds(ORIGIN,i,recipient_seed=31419000+i)[1]
        assert h['i']==i and len(h['rows'])==4
        for (_,y),q in zip(targets,h['rows']):
            first,_,error=q['forecast']
            assert abs(first-error-float(y[8+q['ids']['learned']]))<2.e-6
            for k in BUYERS:
                raw[k].append(q['loss'][q['ids'][k]])
            raw['random'].append(mean(q['loss']))
            actual+=1
    for k in raw:
        assert abs(mean(raw[k])-summary['mean'][k])<1.e-10
        if k!='learned':
            assert abs((mean(raw[k])-mean(raw['learned']))-summary['gain'][k]['mean'])<1.e-10
    return actual


def run():
    t=time.process_time()
    rule=json.loads((BASE/'action_rule.json').read_text())
    trained=json.loads(json.dumps(train(read('action_archive',8)),allow_nan=False))
    assert all(rule[k]==trained[k] for k in rule if not k.startswith('cpu'))
    data=read('action_panel',2)
    report=json.loads((BASE/'action_results.json').read_text())
    n=checks(data,report)
    rejected=[]
    for change in ('repeated history','replaced answer','altered acquisition','lost candidate','mispriced control','impossible score'):
        v=copy.deepcopy(data)
        item=v[0]['rows'][0]
        if change=='repeated history':
            v[-1]=v[-2]
        elif change=='replaced answer':
            item['forecast'][2]+=1
        elif change=='altered acquisition':
            item['actual']+=.01
        elif change=='lost candidate':
            item['loss'].pop()
        elif change=='mispriced control':
            item['check']+=.02
        else:
            item['loss'][3]=-1.
        try:
            analyze(v)
            checks(v,report)
        except (AssertionError,ValueError):
            rejected.append(change)
        else:
            raise AssertionError('uncaught '+change)
    return dict(trained_again=True,answers=n,rejected=rejected,cpu=time.process_time()-t)


if __name__=='__main__':
    print(json.dumps(run(),indent=1))
