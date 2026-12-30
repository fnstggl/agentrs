"""Internal check against committed graphs and freshly generated service answers."""
from collections import Counter
from pathlib import Path
import json
import numpy as np
from lab.graph import check
from work.route import canonical,digest
from .archive import read
from . import host,features,project,opposition
from .structure import path,dense

ROOT=Path(__file__).parent


def validate():
    counts=Counter()
    for h in range(8):
        raw=json.loads((ROOT/f'service-{h}.json').read_bytes())
        held=read('held',h)
        rival=read('rivals',h)
        check(len(raw['rows'])==32)
        for j,stream in enumerate(raw['rows']):
            r=held[j//2]
            g,k=stream['g'],stream['k']
            check((g,k)==(r['group'],r['kind']))
            check(stream['order']==([32] if j%2 else [4,8,16,32]))
            z,f=host.draw(g)[k]
            for n in stream['order']:
                word=host.stream(g,f'request-{n}',16,10)
                truth=np.array([host.answer(z,f,a,b) for a,b in word])
                paid=rival[j//2]['paid'][:n]
                bias,x=features.matrix([p[:2] for p in paid])
                head,labels=features.signals(paid)
                x=x.astype(float)
                coef=np.linalg.solve(x.T@x+12*np.eye(84),x.T@(labels-1-bias))
                ridge=project.quantize(dense(path([coef]*3)[-1]))
                if np.array_equal(bias>=0,labels):
                    ridge=[]
                choices={'count':[],'ridge':ridge,'learn':r['data'][str(n)]['graphs']['rolling']}
                for tag,w in choices.items():
                    key=digest(opposition.encode(w).encode())
                    outputs=(project.predict(w,word) if w else features.predict([[]],word)[0])^head
                    for a in dict(count=['counter'],ridge=['solve','accumulate'],
                                  learn=['retain','memo','erase','fresh'])[tag]:
                        row=stream['records'][a]['record'][str(n)]
                        check(row['hash']==key and row['outputs']==digest(outputs.astype(np.uint8).tobytes()))
                        check(row['head']==head and row['bytes']<=1<<20)
                        check(row['cpu']<=2. and not row['miss'])
                        check(row['correct']==int((outputs==truth).sum()))
                        counts[tag]+=1
    return dict(counts)


if __name__=='__main__':
    print(canonical(validate()).decode())
