"""A separate conflict calculation on fixed consecutive blocks, see block8.md."""
from collections import Counter
from itertools import combinations
from pathlib import Path
import base64
import json
import lzma
import sys

import numpy as np

if __package__:
    from . import check_rank as rank
else:
    import check_rank as rank

w=rank.w
check=w.check
HERE=Path(__file__).parent
PLAN='f4be15b31a85af453d44c6570ef389b2097b2efa8d8c99e00fc414e61e9dd933'
FOUR=list(combinations(range(8),4))
HYPER=np.array([sum(1<<i for i in combo) for combo in FOUR],dtype=np.uint8)
COLUMNS=np.arange(256)
SIZE=np.array([int(i).bit_count() for i in COLUMNS])
INCIDENCE=((HYPER[:,None]&COLUMNS[None,:])==HYPER[:,None]).astype('u1')


def solve(conflicts):
    # Each entry of the product is 0..70.
    valid=(np.asarray(conflicts,dtype='u1')@INCIDENCE)==0
    chosen=(valid*SIZE).argmax(axis=1)
    return chosen,8-SIZE[chosen]


def case(record,scan):
    Y,Z,_=rank.clone_table(record,scan)
    pairs=np.asarray([ids for ids,_ in record['pairs']])
    check(sorted(pairs.ravel().tolist())==list(range(120)),'row partition')
    rows=np.concatenate((np.broadcast_to(Z,(60,2,128)),Y[pairs]),axis=1)
    blocks=rows.reshape(60,4,16,8).transpose(0,2,1,3).reshape(-1,4,8)
    sub=blocks[:,:,np.asarray(FOUR)].transpose(0,2,1,3).reshape(-1,4,4)
    passed=np.concatenate([rank.passing(batch,2) for batch in np.array_split(sub,8)]).reshape(-1,70)
    chosen,bounds=solve(passed)
    all_pairs=[]
    for j,group in enumerate(pairs):
        facts=[]
        for h in range(16*j,16*(j+1)):
            mask=int.from_bytes(np.packbits(passed[h],bitorder='little').tobytes(),'little')
            facts.append([format(mask,'018x'),int(chosen[h])])
        all_pairs.append([group.tolist(),facts])
    key,kind=record['key'],record['kind']
    summary=dict(key=key,kind=kind,cells=int(Y.size),blocks=len(blocks),tests=int(passed.size),
                 conflicts=int(passed.sum()),bound=int(bounds.sum()),
                 previous=sum(len(q) for _,q in record['pairs']),
                 histogram=np.bincount(bounds,minlength=6).tolist())
    return dict(key=key,kind=kind,pairs=all_pairs),summary


def run(root,save=False):
    check(w.sha((HERE/'block8.md').read_bytes())==PLAN,'specification commitment')
    raw=lzma.decompress(base64.b64decode((root/'rank.json.xz.b64').read_bytes()))
    table=json.loads(raw)
    check(w.sha(raw)==json.loads((root/'rank.json').read_bytes())['sha'],'source')
    expected=[(g,k) for g in range(61200,61208) for k in ('Touch','Fuse')]
    check([(r['key'],r['kind']) for r in table]==expected,'groups')
    scans=json.loads((root/'review/scan_check.json').read_bytes())['rows']
    index={(r['key'],r['kind']):r for r in scans}
    records=[]
    rows=[]
    counts={k:Counter() for k in ('Touch','Fuse','pooled')}
    for r in table:
        data,row=case(r,index[r['key'],r['kind']])
        records.append(data)
        rows.append(row)
        for name in (r['kind'],'pooled'):
            counts[name].update({k:v for k,v in row.items() if k not in ('key','kind','histogram')})
    blob=w.canonical(records)
    target=HERE/'block8.json.xz.b64'
    if save:
        with target.open('xb') as f:
            f.write(base64.encodebytes(lzma.compress(blob)))
    check(lzma.decompress(base64.b64decode(target.read_bytes()))==blob,'record replay')
    return dict(prerecord=PLAN,input=w.sha(raw),sha=w.sha(blob),rows=rows,summary=counts)


if __name__=='__main__':
    save='--save' in sys.argv[1:]
    args=[a for a in sys.argv[1:] if a!='--save']
    print(w.canonical(run(Path(args[0]) if args else Path('spacing'),save)).decode())
