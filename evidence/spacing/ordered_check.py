"""Independent signed fits and D01 execution on the second reader's decisions."""
import json
from collections import Counter
from pathlib import Path
from .review import check_width as w

ROOT = Path(__file__).parent/'review'


def read(name):
    return json.loads((ROOT/f'ordered_{name}.json').read_bytes())


def run():
    source = read('locks')
    judge = read('grades')
    timing = read('times')
    w.check(w.sha(source)==judge['locks']==timing['locks'],'archive commitment')
    stats = Counter()
    output = {k:[] for k in w.KINDS}
    for i,(row,score,duration) in enumerate(zip(source['rows'],judge['rows'],timing['rows'],strict=True)):
        g,k = 61200+i//5,w.KINDS[i%5]
        for d in [row,score,duration]:
            w.check([d['key'],d['case']]==[g,k],'unit order')
        x,y = row['x'],row['y']
        w.check(len(x)==len(y)==32 and x[:2]==[[0],[1]],'length or opening')
        _,e,abc,s = w.font(g,k)
        goals = w.goals(g)
        z = w.measurements(x+goals,k,e)
        all_y = [w.value(v,abc,s) for v in z]
        w.check(all_y[:32]==y and score['truth']==w.sha(all_y[32:]),'targets')
        stats.update({name:v for name,v in w.bill(x).items() if name!='lengths'})
        stats['cpu_ns'] += duration['total']
        proposals = row['offers']
        w.check(len(proposals)==32,'purchases')
        work = []
        for j,q in enumerate(proposals):
            w.check(q['commit']==w.sha([x[:j],y[:j],x[j],q['work']]),'commit')
            work.append(q['work'])
        trial = []
        for t in (16,32):
            lock = row['locks'][str(t)]
            data = {a:b for a,b in lock.items() if a!='commit'}
            w.check(w.sha(data)==lock['commit'] and lock['prefix']==w.sha([x[:t],y[:t]]),'lock')
            work.append(lock['work'])
            raw = w.assemble(*lock['model'])
            w.check(w.sha(raw)==lock['program'] and len(raw)==lock['bytes'],'program')
            design = w.execute(raw,x+goals)
            for n in ([16,32] if t==16 else [32]):
                key = ('fresh' if n==t else 'frozen')+str(n)
                target = score['grades'][key]
                rank,coeff = w.fit(design[:n],y[:n])
                w.check(max(abs(s*float(c)-v) for c,v in zip(coeff,target['head']))<1e-9,'fit')
                pred = w.predict(design,coeff,s)
                w.check(w.score(pred[:n],y[:n])==target['paid'],'paid')
                w.check(w.sha(pred[32:])==target['predictions'],'prediction')
                hits = w.score(pred[32:],all_y[32:])
                w.check(hits==target['held'],'quality')
                if t==32:
                    w.check(design==z and hits[0]==128,'fresh reconstruction')
                trial.append(hits)
                stats['fits'] += 1
        output[k].append(trial)
        for bill in work:
            for name in ('assignments','filters','predictions','edge_checks','simulated_goals','copied_bytes'):
                stats[name] += bill.get(name,0)
    w.check(i==39,'count')
    return dict(source=w.sha(source),bill=dict(stats),rows=output)


if __name__=='__main__':
    print(w.canonical(run()).decode())
