"""Rebuild the attribution from the saved purchase and prediction records."""
from pathlib import Path
import json,statistics as st


def read(pattern):
    return [json.loads(l) for p in sorted(Path("evidence").glob(pattern)) for l in p.read_text().splitlines()]


def verify():
    prior=read('protected_?.jsonl')
    new=read('which_panel.jsonl')
    assert len(new)==len(prior)==12
    gaps=[]
    replay=[]
    moved=[]
    for i,(b,r) in enumerate(zip(new,prior)):
        assert b['i']==r['i']==i and b['seed']==r['seed']==4170000+i*3000
        assert len(b['rows'])==len(r['rows'])==4
        paired=[]
        again=[]
        for j,(p,t) in enumerate(zip(b['rows'],r['rows'])):
            a=p['arms']
            for k,v in t['arms']['saved'].items():
                if k!='cpu':
                    assert a['saved'][k]==v
            assert all(arm['fits']==143200 and len(set(s[0] for s in arm['path']))==4 for arm in a.values())
            assert p['mode']==('related','changed')[j%2]
            if j%2==0:
                again.append(a['replay']['loss']-a['saved']['loss'])
            paired.append((1-2*(j%2))*(a['swapped']['loss']-a['saved']['loss']))
            moved.append([int([s[0] for s in a[k]['path']]!=[s[0] for s in a['saved']['path']]) for k in ['swapped','replay']])
        replay.append(st.mean(again))
        gaps.append(st.mean(paired))
    stats=json.loads(Path('evidence/which_panel.json').read_text())
    assert abs(st.mean(gaps)-stats['matched_advantage'][0])<1e-6
    assert abs(st.mean(replay)-stats['related']['replay']['gap'][0])<1e-6
    assert stats['fits']==143200*48*3
    assert sum(v>0 for v in gaps)==stats['positive']
    return dict(history_differences=gaps,replay_differences=replay,
                purchases_changed_vs_swapped_replay=list(map(sum,zip(*moved))),
                matched=st.mean(gaps),without_largest=st.mean(sorted(gaps)[:-1]))

if __name__=='__main__':
    print(json.dumps(verify(),indent=1))
