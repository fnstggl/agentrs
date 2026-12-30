"""Join step-matched diagnostic records to both previous independent readers."""
import base64
import json
import lzma
from pathlib import Path
import numpy as np
from lab.graph import check
from work.route import canonical,digest

ROOT=Path(__file__).parent


def load(p):
    return json.loads(lzma.decompress(base64.b64decode(p.read_bytes().strip(),validate=True)))


def inspect():
    ledger=load(ROOT/'review/full_reward_rows.xz.b64')
    official=json.loads((ROOT/'review/full_reward.json').read_text())
    summary=json.loads((ROOT/'diversity.json').read_text())
    table=summary['agents']
    for h in range(8):
        data=ledger[h]
        check(digest(json.dumps(data,separators=(',',':')).encode())==official['histories'][h]['rows'])
        a=load(ROOT/f'diversity-{h}.xz.b64')
        b=load(ROOT/f'challenge-{h}.xz.b64')
        blocks,steps=load(ROOT/f'lessons-{h}.xz.b64')
        check((a['h'],b['h'])==(h,h))
        check(len(a['trace'])==360 and a['updates']==1080)
        check([x[2] for x in a['trace']]==[x[0] for x in steps[1]['log']])
        check(a['queries']==9*128*sum(v['n']+66 for v in blocks[0]['lessons']))
        check(a['pulses']==9*128*sum(32*(v['n']+50)+48*16 for v in blocks[0]['lessons']))
        for k in ('credit','early'):
            check(a['weights'][k]==b['weights'][k])
        for row,z,case in zip(a['rows'],data,b['rows'],strict=True):
            for k in ('credit','early'):
                j=official['arms'].index(k)
                check(row[k]['pick']==z[0][j])
                check(all(row[k][u]==v for u,v in case['results'][k].items()))
                check(max(abs(np.asarray(row[k]['full'])-np.asarray(z[3][j])/16/z[1]))<1.e-10)
            for k in ('refresh','replay'):
                for key in ('gain','full'):
                    for d,p in enumerate(row[k]['pick']):
                        # Identical choices have identical potential rewards.
                        for j,v in enumerate(z[0]):
                            if v[d]==p:
                                target=z[2][j][d]/2048 if key=='gain' else z[3][j][d]/(16*z[1])
                                check(abs(row[k][key][d]-target)<1.e-10)
        for arm,record in table.items():
            for key,values in record.items():
                check(np.array_equal(np.mean([row[arm][key] for row in a['rows']],0),values[h]))
    def value(arm,name):
        return np.array(table[arm][name])
    out={}
    for name in ('gain','full'):
        rows={k:value(k,name) for k in table}
        def mean(k):
            return rows[k].mean(0)
        out[name]=dict(points={k:(100*mean(k)).tolist() for k in rows},
             fraction=((mean('replay')-mean('early'))/(mean('credit')-mean('early'))).tolist(),
             positive={k:(rows['credit']>rows[k]).sum(0).tolist() for k in ('early','refresh','replay')})
    return out


if __name__=='__main__':
    print(canonical(inspect()).decode())
