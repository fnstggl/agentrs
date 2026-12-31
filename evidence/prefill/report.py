"""Cold results and evidence-compatible alternatives, without querying new forms."""
from collections import Counter,defaultdict
from pathlib import Path
import sys
import numpy as np
from work.route import digest,canonical
from lab.prefill import results,check,build,probe
from lab.infix import apply_head
from .screen import links,KINDS,BUYERS,load,code


def distinguish(stats,x,y):
    if stats['fallback']:
        return None
    pool = stats['survivors']
    def mark(m):
        return m[0],m[1],links(m).tobytes()
    first = pool[0]
    j = next((i for i,m in enumerate(pool) if mark(m)!=mark(first)),None)
    if j is None:
        return None
    other = pool[j]
    a,b = links(first),links(other)
    changed = a!=b
    i,k = np.argwhere(changed if changed.any() else a)[0].tolist()
    writes = [(i,2)]*(1 if changed.any() else 2)
    short = probe(writes,k)
    long = [short[0]]+[7]*(5-len(writes))+short[1:]
    scores = []
    for idx in (0,j):
        raw = build(pool[idx]).dump()
        z = apply_head(results(raw,x+[short,long]),stats['flags'][idx])
        check(z[:-2].tolist()==y and z[-1]==z[-2])
        scores.append(int(z[-1]))
    check(scores[0]!=scores[1])
    return dict(index=[0,j],inquiry=short,padded=long,answers=scores)


def report(root):
    scores,work,bill = defaultdict(Counter),Counter(),defaultdict(Counter)
    amb = {}
    cpu = Counter()
    for buyer in BUYERS:
        for phase in ('buy','16','32'):
            check(load(root/phase/buyer/'key')==code())
        for g in range(16):
            for k in KINDS:
                name = f'{g}-{k}.json'
                def read(phase):
                    a,time = load(root/phase/buyer/name)
                    cpu[phase] += time['total'][0]
                    work['peak_kib'] = max(work['peak_kib'],time['peak'])
                    return a,time
                acquisition,t = read('buy')
                tape = acquisition['tape']
                bill[buyer].update(tape['bill'])
                cpu[buyer+'-acquire'] += t['acquire'][0]
                for n,model in acquisition['locks'].items():
                    key = f'{buyer}-{k}-{n}'
                    d = scores[key]
                    d['cases'] += 1
                    grade,_ = read(n)
                    check(grade['lock']==digest(canonical(acquisition['locks'])))
                    for arm,info in model['stats'].items():
                        cpu[arm] += t[n][arm][0]
                        d[arm+'-paid'] += info['cost']
                        d[arm+'-fit'] += int(info['cost']==0)
                        if 'history' in info:
                            for h in info['history']:
                                for z in h['rounds']:
                                    work[arm+'-attempts'] += 128
                                    for label in ('accepted','fit','duplicate','repairs'):
                                        work[arm+'-'+label] += z[label]
                        else:
                            d[arm+'-fallback'] += int(info['fallback'])
                            for h in info['strata'].values():
                                for label in ('attempts','accepted','unused_slot'):
                                    work[arm+'-'+label] += h[label]
                    witness = distinguish(model['stats']['extended'],tape['x'][:int(n)],tape['y'][:int(n)])
                    if witness:
                        d['divided'] += 1
                        amb[key+'-'+str(g)] = witness
                    for label,r in grade['scores'].items():
                        arm,m = label.split('-')
                        check(r['sha']==acquisition['locks'][m]['graphs'][arm]['sha'])
                        for field in ('hits','correct','extra','missing','mode','loss'):
                            d[label+'-'+field] += int(r[field])
                        d[label+'-perfect'] += int(r['hits']==128)
                        work['deployments'] += 1
    check(len(scores)==30 and all(r['cases']==16 for r in scores.values()))
    return dict(scores=scores,cpu=cpu,bill=bill,work=work,disagreements=amb)


if __name__=='__main__':
    print(canonical(report(Path(sys.argv[1]))).decode())
