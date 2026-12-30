"""Independent resettable practice. No graph, model or hidden binding in exported training data."""
from pathlib import Path
from random import Random
from time import process_time
import sys
from work.route import canonical,commit_once,digest
from .plant import systems,environment,OPEN


def batch(step):
    rng=Random(901842+step)
    def run():
        trial=[rng.randrange(4096) for _ in range(4)]
        if rng.randrange(4)==0:
            trial[2]=4095
        return tuple(trial)
    questions=OPEN+((0,0,0,1365),(0,0,4095,1365))+tuple(run() for _ in range(28))
    future=tuple(run() for _ in range(32))
    rows=[]
    for j in range(20):
        spec=systems(100000+step*20+j)[('select','store')[j%2]]
        inquiry,tape=environment(spec)
        witness,extra=environment(spec)
        observed=[inquiry(q) for q in questions]
        target=[witness(q) for q in future]
        if len(tape)!=32 or len(extra)!=32:
            raise ValueError('incomplete practice')
        rows.append([observed,target])
    return dict(questions=questions,future=future,rows=rows,calls=1280,presses=5120)


def generate(out):
    out.mkdir(parents=True,exist_ok=True)
    hashes=[]
    for step in range(500):
        path=out/f'{step}.json'
        if not path.exists():
            start=process_time()
            body=canonical(batch(step))
            commit_once(path,body)
            print(step,digest(body),process_time()-start,flush=True)
        hashes.append(digest(path.read_bytes()))
    commit_once(out/'index',canonical(hashes))


if __name__=='__main__':
    generate(Path(sys.argv[1]))
