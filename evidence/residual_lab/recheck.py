"""Post-compiler audit of every delivered graph and learned vocabulary."""
import json
from hashlib import sha256
from .practice import load,read
from .infer import Generator
from .certificate import certificate
def main():
    keys=set()
    n=0
    for h in range(20,28):
        m=load(h)
        g=Generator(m)
        k=frozenset(c for c,b in g.items)
        if k not in keys:
            proof=certificate(m)
            assert proof['equivalent']
            keys.add(k)
        for r in read('audit'+str(h)):
            code=tuple(r['code']) if r['code'] is not None else None
            j=g.items.index((code,tuple(r['binding'])))
            for tag in ('joined','sham','cut','restore'):
                digest=sha256(g.raw(j,tag).encode()).hexdigest()
                for horizon in ('16','32'):
                    assert r['outputs'][horizon]['outputs'][tag][0]==digest
                    n+=1
    return dict(unique_sets=len(keys),compiled=proof,checked=n)
if __name__=='__main__':print(json.dumps(main()))
