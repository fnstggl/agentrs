"""Independent check of consecutive 16-column obstructions and minimizers."""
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
FOUR=list(combinations(range(16),4))
I=np.array(FOUR)
Q=[sum(1<<i for i in t) for t in FOUR]
# Bit j records that all the left (right) columns in quartet j are
# admitted in one proposed half. A full set is legal iff no passing
# quartet has been admitted in both halves.
LOW=[sum(1<<j for j,q in enumerate(Q) if (q&255)&~s==0) for s in range(256)]
HIGH=[sum(1<<j for j,q in enumerate(Q) if (q>>8)&~s==0) for s in range(256)]
ORDER=sorted(range(256),key=lambda s:(-s.bit_count(),s))


def witness(conflicts):
    low=[s for s in ORDER if not (conflicts & LOW[s] & HIGH[0])]
    high=[s for s in ORDER if not (conflicts & LOW[0] & HIGH[s])]
    best=0
    for a in low:
        if a.bit_count()+high[0].bit_count()<best.bit_count():
            break
        possible=LOW[a]&conflicts
        for b in high:
            if a.bit_count()+b.bit_count()<best.bit_count():
                break
            if not possible&HIGH[b]:
                t=(b<<8)+a
                if t.bit_count()>best.bit_count() or t<best:
                    best=t
                break
    return best


def generate(blocks):
    masks=[]
    for batch in np.array_split(blocks,80):
        # 6 blocks x 1820 four-column tests
        A=batch.transpose(0,2,1)[:,I].transpose(0,1,3,2)
        passed=rank.passing(A.reshape(-1,4,4),2).reshape(len(batch),-1)
        for z in np.packbits(passed,axis=1,bitorder='little'):
            masks.append(int.from_bytes(z.tobytes(),'little'))
    return masks


def compare(result,bits,masks,solutions):
    check(all(s.bit_length()<=bits for s in solutions),'column mask')
    digest=w.sha([format(m,'x') for m in masks])
    check(result['masks']==digest,'quartets')
    check(result['subsets']==solutions,'maximal solutions with tie order')
    loss=sum(bits-s.bit_count() for s in solutions)
    passing=sum(m.bit_count() for m in masks)
    check(result['loss']==loss and result['passing']==passing,'counts')
    return Counter(blocks=len(masks),passing=passing,loss=loss)


def read(root):
    raw=(root/'overlap.json').read_bytes()
    results=json.loads(raw)
    clone=lzma.decompress(base64.b64decode((root/'rank.json.xz.b64').read_bytes()))
    check(w.sha(clone)==json.loads((root/'rank.json').read_bytes())['sha'],'input commitment')
    scans=json.loads((root/'review/scan_check.json').read_bytes())['rows']
    index={(r['key'],r['kind']):r for r in scans}
    old=lzma.decompress(base64.b64decode((root/'review/block8.json.xz.b64').read_bytes()))
    check(w.sha(old)==json.loads((root/'review/block8.json').read_bytes())['sha'],'8-column commitment')
    expected=[(g,k) for g in range(61200,61208) for k in ('Touch','Fuse')]
    totals={k:Counter() for k in ('Touch','Fuse','pooled')}
    rows=[]
    for key,r,p,d in zip(expected,json.loads(clone),json.loads(old),results,strict=True):
        check(all((v['key'],v['kind'])==key for v in (r,p,d)),'case')
        Y,Z,_=rank.clone_table(r,index[key])
        pairs=[ids for ids,q in r['pairs']]
        check(sorted(i for pair in pairs for i in pair)==list(range(120)),'row partition')
        check(pairs==[ids for ids,_ in p['pairs']],'different pair order')
        tab=np.stack([np.vstack((Z,Y[pair])) for pair in pairs])
        blocks=tab.reshape(60,4,8,16).transpose(0,2,1,3).reshape(480,4,16)
        m16=generate(blocks)
        s16=[witness(m) for m in m16]
        h16=compare(d['counts']['16'],16,m16,s16)
        m8,s8=zip(*[(int(u,16),t) for _,chunks in p['pairs'] for u,t in chunks],strict=True)
        h8=compare(d['counts']['8'],8,m8,list(s8))
        for j,v in enumerate(s16):
            check(v.bit_count()<=sum(t.bit_count() for t in s8[2*j:2*j+2]),'weaker block')
        entry=dict(loss8=h8['loss'],loss16=h16['loss'],passing16=h16['passing'],tests16=len(m16)*len(Q),
                   verified16=len(m16),verified8=len(m8),cells=int(Y.size))
        for k in (key[1],'pooled'):
            totals[k].update(entry)
        rows.append(dict(key=key[0],kind=key[1],**entry))
    return dict(overlap_sha=w.sha(raw),rows=rows,summary=totals)


if __name__=='__main__':
    print(w.canonical(read(Path(sys.argv[1]) if len(sys.argv)>1 else Path('spacing'))).decode())
