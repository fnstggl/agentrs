"""Reproduce the incumbent and lift only its operand-disjointness restriction."""
import json
from pathlib import Path
from functools import lru_cache
from lab.scoped import OPS, ATOMS, join, enumerate_syntax, size, predict, fit, mask
from work import document
from work.screen import evaluate

@lru_cache(None)
def grow(limit=4):
    levels = [{},dict(zip(ATOMS,range(6)))]
    bank = levels[1].copy()
    for n in range(2,limit+1):
        layer = {}
        for i in range(1,n//2+1):
            for a,x in levels[i].items():
                for b,y in levels[n-i].items():
                    for op in OPS:
                        m=join(op,a,b)
                        if m and m not in bank:
                            layer.setdefault(m,(op,x,y))
        bank.update(layer)
        levels.append(layer)
    return bank

def analyze():
    old=enumerate_syntax()
    new=grow()
    if not set(old)<=set(new): raise ValueError("grammar shrinkage")
    data=json.loads((Path(__file__).parents[1]/'work/screen.json').read_text())['rows']
    results=[]
    for row in data:
        k=row['case']
        truth=sum(document.render(k,document.fresh(i,22,0))<<i for i in range(64))
        rows=row['first']+[[x,y] for x,_,y in row['probes']]
        rec=dict(case=k,mode=row['mode'])
        for name,bank in [('old',old),('expanded',new)]:
            floor=min(min((m^truth).bit_count(),64-(m^truth).bit_count()) for m in bank)
            rec[name]={'floor':floor}
            for n in (16,32):
                seen=rows[:n]
                observed=sum(1<<x for x,_ in seen)
                labels=sum(y<<x for x,y in seen)
                def loss(m):
                    e=((m^labels)&observed).bit_count()
                    return min(e,n-e)
                err=min(map(loss,bank))
                candidates=[m for m in bank if loss(m)==err]
                chosen=candidates[0]
                score=64-(truth^predict(chosen,fit(chosen,seen))).bit_count()
                rec[name][str(n)]=dict(paid_errors=err,ties=len(candidates),correct=score,leaves=size(bank[chosen]))
        results.append(rec)
    return dict(old=len(old),expanded=len(new),cases=results)
if __name__=='__main__':
    print(json.dumps(analyze(),sort_keys=True))
