from itertools import product
from collections import Counter
import random,json
from consistency import Relations
from consistent import Editor
from audit import load_data
from prepare import load
from panel import grade,digest

def verify():
    rng=random.Random(227)
    counter=Counter()
    for _ in range(100):
        f=Relations()
        facts=[]
        for n in range(1,6):
            keys=[rng.randrange(6) for j in range(rng.randint(1,4))]
            rows=[tuple(rng.randrange(3) for _ in keys) for j in range(rng.randint(1,8))]
            f.append(keys,rows)
            facts.append((keys,rows))
            for remap in ([0,1,2,3,4,5],[0,0,1,1,2,2],[rng.randrange(3) for j in range(6)]):
                fields=sorted({remap[j] for k,r in facts for j in k})
                brute=set()
                for v in product(range(3),repeat=len(fields)):
                    env=dict(zip(fields,v))
                    if all(tuple(env[remap[j]] for j in k) in r for k,r in facts):
                        brute.add(v)
                live={tuple(m[k] for k in fields) for m in f.search(lambda j:remap[j],Counter())}
                if live!=brute:
                    raise AssertionError((facts,live,brute))
                counter['exact_sets']+=1
                counter['unsatisfiable']+=int(not brute)
    print(dict(counter))

def regression():
    rec=load_data('proofs')[1]['rows'][7]
    obs=Editor(rec['prefix'],load()[0])
    for _,w,y in rec['logs']['live']['events']:
        obs.pay(w,y)
    raw=obs.export()
    words,ys=zip(*obs.obs.tape)
    hits=int((grade(words,[raw])[0]==ys).sum())
    print(dict(paid=hits,total=sum(map(len,ys)),stats=dict(obs.counts),graph=digest(raw)))
    assert hits==128
if __name__=='__main__':
    verify()
    regression()
