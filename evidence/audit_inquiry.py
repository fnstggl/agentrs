"""Independent arithmetic on public rows. No model or query labels needed."""
from pathlib import Path
import json,math,statistics as st


root=Path(__file__).parent


def read(name):
    return json.loads((root/(name+'.json')).read_text())


def records(name):
    blocks=[json.loads(line) for f in sorted(root.glob(name+'_?.jsonl')) for line in f.read_text().splitlines()]
    assert [b['i'] for b in blocks]==list(range(16))
    assert all(len(b['rows'])==4 for b in blocks)
    return [r for b in blocks for r in b['rows']]


def check_inquiry():
    rows=records('inquiry')
    ref=read('inquiry_audit')
    names=['variance','learned','geometry','product','shuffled','repeated','misdirected']
    for i,r in enumerate(rows):
        a=r['arms']
        assert set(a)==set(names)
        assert r['kind']==('open','restricted')[i%2] and r['j']==(i//2)%2
        assert len(set(v['curve'][0] for v in a.values()))==1
        assert a['learned']['ids'][0]==a['misdirected']['ids'][0]
        for v in a.values():
            assert len(v['ids'])==len(set(v['ids']))==len(v['forecasts'])==4
            assert all(0<=j<48 for j in v['ids']) and v['fits']==143200
            assert len(v['curve'])==5 and all(0<=z<math.inf for z in v['curve'])
    def compare(k):
        arms=[r['arms'] for r in rows]
        z=[a[k] for a in arms]
        losses=[a['curve'][-1] for a in z]
        gap=[v-a['learned']['curve'][-1] for v,a in zip(losses,arms)]
        groups=[st.mean(gap[i:i+4]) for i in range(0,64,4)]
        q=ref['all'][k]
        for j in range(5):
            assert abs(st.mean(v['curve'][j] for v in z)-q['curve'][j])<1.e-7
        assert abs(st.mean(groups)-q['delta'][0])<1.e-6
        assert abs(sum(v['cpu'] for v in z)-q['cpu'])<.001
        return dict(median=st.median(losses),win_histories=sum(g>0 for g in groups),
                    above_point_one=sum(v>.1 for v in losses),mean_delta_without_best=st.mean(sorted(groups)[:-1]),
                    mean_delta_without_worst=st.mean(sorted(groups)[1:]),
                    changed_wiring=sum(a['initial']!=a['graph'] for a in z),
                    label_set_changed=sum(set(a[k]['ids'])!=set(a['learned']['ids']) for a in arms),
                    restricted_breaks_per_task=st.mean(a[k]['breaks'] for a in arms[1::2]),
                    shadow_cpu=sum(v.get('shadow_cpu',0.) for v in z))
    return {k:compare(k) for k in names}


def check_mentor():
    rows=records('mentor')
    ref=read('mentor_audit')
    names=list(map(tuple,read('mentor_lock')['names']))
    assert len(names)==len(set(names))==88
    for j,r in enumerate(rows):
        assert len(r['choices'])==88 and r['j']==j%4
        assert len(r['loss'])==48 and all(math.isfinite(x) and x>=0 for x in r['loss'])
        assert all(0<=q<48 for q in r['choices'])
        assert r['choices'][names.index(((j//4)%4,'self3','child'))]==r['live']
        assert abs(r['loss'][r['live']]-r['actual'])<2.e-5
    for i,name,role in names:
        choice=lambda r,v:r['choices'][names.index((i,v,role))]
        delta=st.mean(r['loss'][choice(r,name)]-r['loss'][choice(r,'self3')] for r in rows)
        assert abs(ref[role][name]['by_start'][i]-delta)<1.e-7
    for name in ['variance','geometry','product']:
        assert abs(st.mean(r['loss'][r['controls'][name]] for r in rows)-ref['controls'][name])<1.e-7
    return dict(live=len(rows),max_error=max(abs(r['actual']-r['loss'][r['live']]) for r in rows),distinct_per_task=st.mean(len(set(r['choices'])) for r in rows))


if __name__=='__main__':
    print(json.dumps(dict(inquiry=check_inquiry(),mentor=check_mentor()),indent=2))
