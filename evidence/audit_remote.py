"""Recheck action overlap, paired loss estimates and timing from raw records."""
import json,statistics as st
from pathlib import Path


def check():
    data=[json.loads(l) for p in sorted(Path('evidence').glob('remote_?.jsonl')) for l in p.read_text().splitlines()]
    report=json.loads(Path('evidence/remote_panel.json').read_text())
    assert len(data)==12
    for i,b in enumerate(data):
        assert b['seed']==5217000+i*3000 and b['i']==i
        assert len(b['rows'])==4
        for j,q in enumerate(b['rows']):
            assert q['novel']==(i+j//2)%2 and q['mode']==('related','changed')[j%2]
            a=q['arms']
            assert set(a)=={'remote','active','frozen_remote','design'}
            assert len({u['eight'] for u in a.values()})==1
            assert a['remote']['path'][0]==a['frozen_remote']['path'][0]
            for v in a.values():
                assert len(v['path'])==len({s[0] for s in v['path']})==4
                assert all(0<=s[0]<48 for s in v['path']) and v['fits']==143200
    out={}
    flat=[r['arms'] for b in data for r in b['rows']]
    for k in flat[0]:
        raw=[a[k]['loss'] for a in flat]
        alt=[a[k]['loss']-a['remote']['loss'] for a in flat]
        paired=[st.mean(alt[i:i+4]) for i in range(0,48,4)]
        ref=report['all'][k]
        assert abs(st.mean(raw)-ref['mean'])<1e-9
        assert abs(st.mean(paired)-ref['remote'][0])<1e-6
        assert sum(v>0 for v in paired)==ref['remote_wins']
        assert abs(sum(a[k]['cpu'] for a in flat)-ref['cpu'])<1e-6
        def path(a,key):
            return [x[0] for x in a[key]['path']]
        out[k]=dict(median=st.median(raw),mean=st.mean(raw),
                    different=sum(path(a,k)!=path(a,'remote') for a in flat),
                    different_set=sum(set(path(a,k))!=set(path(a,'remote')) for a in flat),
                    gain=st.mean(alt),without_best=st.mean(sorted(paired)[:-1]),without_worst=st.mean(sorted(paired)[1:]))
    return out

if __name__=='__main__':
    print(json.dumps(check(),indent=2))
