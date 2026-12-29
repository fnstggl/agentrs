"""Rebuild contrasts from purchase IDs and the 48 losses without PyTorch."""
import json,statistics as st,math
from pathlib import Path

here=Path(__file__).parent
def read(k):
    return json.loads((here/(k+'.json')).read_text())


def inspect(prefix):
    blocks=[json.loads(l) for f in sorted(here.glob(prefix+'_?.jsonl')) for l in f.read_text().splitlines()]
    assert [q['i'] for q in blocks]==list(range(16))
    assert all([a['j'] for a in q['rows']]==list(range(4)) for q in blocks)
    names=list(map(tuple,read(prefix+'_lock')['names']))
    assert len(names)==len(set(names))==(112 if prefix=='consequence' else 88)
    report=read('consequence_results' if prefix=='consequence' else 'mentor_audit')
    rows=[r for g in blocks for r in g['rows']]
    for i,r in enumerate(rows):
        assert len(r['choices'])==len(names) and all(0<=j<48 for j in r['choices'])
        assert len(r['loss'])==48 and all(math.isfinite(v) and v>=0 for v in r['loss'])
        assert r['live']==r['choices'][names.index(((i//4)%4,'self3','child'))]
        assert abs(r['actual']-r['loss'][r['live']])<=2e-5
        assert r['choices'][names.index((i%4,'self1','child'))]==r['choices'][names.index((i%4,'frozen1','child'))]
    selections={key:[r['choices'][j] for r in rows] for j,key in enumerate(names)}
    def by_action(a):
        return [r['loss'][choice] for r,choice in zip(rows,a)]
    def by_key(key):
        return by_action(selections[key])
    for k in ('variance','product','geometry'):
        assert abs(st.mean(by_action([r['controls'][k] for r in rows]))-report['controls'][k])<1.e-7
    mean='mse' if prefix=='consequence' else 'mean'
    for role in ['child','direct']:
        for k,ref in report[role].items():
            vals=[]
            for i in range(4):
                target=by_key((i,'self3',role))
                v=by_key((i,k,role))
                vals+=v
                assert abs(st.mean(v)-st.mean(target)-ref['by_start'][i])<1.e-6
            assert abs(st.mean(vals)-ref[mean])<1.e-7
    best=[min(r['loss']) for r in rows]
    variance=by_action([r['controls']['variance'] for r in rows])
    costs=[r['actual'] for r in rows]
    pupils=[st.mean(x) for x in zip(*(by_key((i,'self3','child')) for i in range(4)))]
    # Post hoc only. Decompose terminal loss into the floor under
    # perfect acquisition given this solver, and excess above that floor.
    def compare(risk):
        regret=[p-b for p,b in zip(risk,best)]
        return dict(mse=st.mean(risk),regret=st.mean(regret),
                    worst_five_regret_share=sum(sorted(regret)[-5:])/sum(regret),
                    improved=sum(p<r['before'] for p,r in zip(risk,rows)))
    out=dict(all_live=compare(costs),all_pupils=compare(pupils),variance=compare(variance),
             oracle_mean=st.mean(best),even_best_worse=sum(x>r['before'] for x,r in zip(best,rows)),
             no_action_below_point_one=sum(x>.1 for x in best),
             worst_five_oracle_share=sum(sorted(best)[-5:])/sum(best),
             oracle_vs_zero=st.mean(min(x,r['before']) for x,r in zip(best,rows)))
    if prefix=='consequence':
        old=[r['revision']['old_mse'] for r in rows]
        assert abs(st.mean(old)-report['live']['locked'])<1.e-7
        out['gradient_conflicts']={k:sum(r[-1] for r in read('consequence_lock')['alignment'] if r[1].startswith(k))
                                 for k in ('self','direct','frozen','ordinary')}
        for name in ['direct3','frozen3','ordinary3','self2']:
            other=[st.mean(z) for z in zip(*(by_key((i,name,'child')) for i in range(4)))]
            d=[x-y for x,y in zip(other,pupils)]
            gaps=[st.mean(d[i:i+4]) for i in range(0,64,4)]
            out[name]=dict(histories_won=sum(x>0 for x in gaps),
                           delta=st.mean(gaps),without_best=st.mean(sorted(gaps)[:-1]),
                           without_worst=st.mean(sorted(gaps)[1:]))
    return out


if __name__=='__main__':
    print(json.dumps({k:inspect(k) for k in ('mentor','consequence')},indent=2))
