from random import Random
from .host import read
from .induction import induce,witness
from .expert import ALPH,distill
import json

def collect(i):
    kind=('csv','shell')[i]
    order=Random(f'token/{i}').sample(range(5),5)
    def ask(w):
        text='x'
        y=[read(kind,text)]
        for a in w:
            text+=ALPH[order[a]]
            y.append(read(kind,text))
        return y
    m=induce(5,ask)
    # Post hoc evaluator alone.
    H,Y,_=distill(kind,4)
    counter=witness(m,dict(H=H[:,order].tolist(),Y=Y.tolist()))
    return dict(model=m,check=dict(order=order,first_difference=counter))
if __name__=='__main__':
    for i in (0,1):print(json.dumps(collect(i),separators=(',',':')),flush=True)
