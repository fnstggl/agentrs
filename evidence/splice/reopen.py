"""Perturb the final eight public words without supplying impossible answers."""
import json
from random import Random
import torch
from work.route import canonical,digest
from lab.graph import check
from lab.future_pairs import forecast
from lab.future_fit import costs,generate
from .paired import cases,ROOT,FOLDER,code
from .course import frozen
from .obscured import A,draw


def update(net,rows):
    signals=forecast(net,rows)
    a=costs(A,rows,*signals)
    result,score,bill=generate(A,rows,a)
    return dict(rows=digest(canonical(rows)),input=digest(b''.join(x.tobytes() for x in signals)),
                costs=digest(b''.join(x.tobytes() for x in a)),scores=digest(score.tobytes()),
                pool=digest(canonical(list(map(code,result)))),
                pick=code(result[0]) if result else None)


def run():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model=frozen('true')
    tests=[]
    for k,i in cases():
        h,rows,_=draw('test-pair',k,i)
        old=update(model,rows[:16])
        new=update(model,rows)
        for n,ob in [(16,old),(32,new)]:
            r=json.loads((FOLDER/f'{k}-{i}-{n}.json').read_bytes())
            b=r['results']['bank']['true']
            check(ob['pool']==digest(canonical(b['pool'])) and ob['scores']==b['score'])
        alternative=rows[:24]
        rng=Random(f'late/dev/{k}/{i}')
        seen={w for w,y in rows}
        while len(alternative)<32:
            w=tuple(rng.randrange(A) for _ in range(rng.randint(2,8)))
            if w in seen:
                continue
            seen.add(w)
            alternative.append([w,h.ask(w)])
        a=update(model,alternative)
        check(update(model,alternative[:16])==old and update(model,rows)==new)
        tests.append([k,i,old,new,a,sum(len(w) for w,y in alternative[24:])])
    return dict(cases=len(tests),changes={k:sum(x[3][k]!=x[4][k] for x in tests)
                for k in tests[0][3]},replacement_events=sum(x[5] for x in tests),
                sha=digest(canonical(tests)))


if __name__=='__main__':
    print(canonical(run()).decode())
