"""Development host. A tiny text editing surface backed by Python StringIO.
Read the visible symbol under the head. Position, contents and command
semantics are absent from the public trace. Reset before every word.
"""
from io import StringIO
from random import Random

def _make(seed,kind):
    rng=Random(f'edit-window/{seed}')
    alphabet=rng.sample(range(4),4)
    keys=rng.sample(range(4),4)
    # Common setup never exercises the fourth (new) operation.
    if kind=='relabel':alphabet=alphabet[1:]+alphabet[:1]
    if kind not in ('keep','relabel','overwrite','insert','erase'):raise ValueError(kind)
    def run(w):
        f=StringIO('ab')
        def see():
            x=f.getvalue()[f.tell():f.tell()+1]
            return alphabet['ab'.index(x) if x else 2]
        values=[see()]
        for a in w:
            pos=f.tell()
            if a==keys[0]:f.seek(max(0,pos-1))
            elif a==keys[1]:f.seek(min(len(f.getvalue()),pos+1))
            elif a==keys[2]:f.seek(0)
            elif a!=keys[3]:raise ValueError('command')
            elif kind=='overwrite' and pos<3:
                f.write('b' if pos%2==0 else 'a')
            elif kind=='insert':
                tail=f.getvalue()[pos:]
                f.write('a'+tail)
                f.truncate(3)
                f.seek(min(3,pos+1))
            elif kind=='erase':
                tail=f.getvalue()[pos+1:]
                f.write(tail)
                f.truncate()
                f.seek(pos)
            values.append(see())
        return values,(f.getvalue(),f.tell())
    setup=[tuple(rng.choices(keys[:3],k=6)) for _ in range(8)]
    return setup,run

def device(seed,kind):
    setup,simulate=_make(seed,kind)
    return setup,lambda w:simulate(w)[0]

def truth(seed,kind):
    # Only the judge uses the private configuration to close the state space.
    _,simulate=_make(seed,kind)
    words=[()]
    ids={simulate(())[1]:0}
    g,y=[],[]
    for w in words:
        y.append(simulate(w)[0][-1])
        row=[]
        for a in range(4):
            z=w+(a,)
            _,config=simulate(z)
            if config not in ids:
                ids[config]=len(ids)
                words.append(z)
            row.append(ids[config])
        g.append(row)
    return dict(graph=g,labels=y)
