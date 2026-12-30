"""Follow up inconclusive independent checks without changing the experiment."""
from .archive import data,canonical,check
from .factor import solve
from .acquire import restore


def run():
    ledger=data()
    extra={}
    for name,(rec,t) in ledger.items():
        if not name.startswith('deletion/'):
            continue
        prefix=name.split('/')[1][:-5]
        origin=ledger['pilot/'+prefix+'-dispute-sat.json'][0]
        for j,o in enumerate(rec['orders']):
            if not o['independent']['complete']:
                paid=restore([origin['rows'][i] for i in o['keep']])
                rules,stats=solve(paid,count=2,budget=300_000_000)
                check(len(rules)<2 and (not rules or canonical(rules[0])==canonical(rec['target'])))
                check(not stats['complete'] or len(rules)==1)
                extra[prefix+'-'+str(j)]=stats
    return extra


if __name__=='__main__':
    print(canonical(run()).decode())
