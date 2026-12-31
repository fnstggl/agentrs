"""Cache measured training and validation arrays in immutable practice blocks."""
from io import BytesIO
import numpy as np
from .collect import CACHE,ROOT,measure
from .practice import data
from .evidence import rules,practice
from work.route import canonical,digest,require,commit_once


def make(start):
    encounters = data('weights',start,start+500)
    values = [practice(x,y,rules(100)) for x,y in encounters]
    arrays = dict(zip(('ids','prob','questions','answers'),map(np.asarray,zip(*values))))
    stream = BytesIO()
    np.savez_compressed(stream,**arrays)
    return stream.getvalue()


def build():
    require(rules(100)==rules(1000)==rules(10000),'must regenerate under changed rules')
    rows = []
    folder = CACHE/'prices'
    folder.mkdir(parents=True,exist_ok=True)
    for start in range(0,10500,500):
        p = folder/f'{start}.npz'
        if not p.exists():
            body,c = measure(make,start)
            row = dict(start=start,cost=c,size=len(body),sha=digest(body))
            commit_once(p,canonical(row)+b'\n'+body)
        import json
        meta,body = p.read_bytes().split(b'\n',1)
        row = json.loads(meta)
        require(row['sha']==digest(body),'data')
        rows.append(row)
    print(sum(r['cost']['cpu'] for r in rows))
    commit_once(ROOT/'features.json',canonical(rows)+b'\n')


def load(start,end):
    import json
    arrays = []
    for base in range(start,end,500):
        p = CACHE/'prices'/f'{base}.npz'
        meta,body = p.read_bytes().split(b'\n',1)
        require(digest(body)==json.loads(meta)['sha'],'data')
        with np.load(BytesIO(body),allow_pickle=False) as block:
            arrays.append([block[key] for key in ('ids','prob','questions','answers')])
    return [np.concatenate(u)[:(end-start)*9//10] for u in zip(*arrays)]


if __name__=='__main__':
    build()
