"""Independent arithmetic and descriptive intervention checks. No grade affects selection."""
from audit_focus import ROOT, analyze, read, verify, json, np
import copy
from statistics import mean

def main():
    data=read()
    a=analyze(data)
    assert a==json.loads((ROOT/'focus_results.json').read_text())
    for key in ('coarse','live','global','standard'):
        for n,j in [('12',0),('32',1)]:
            raw=mean(s['scores'][j]['loss'][key] for d in data for s in d['rows'])
            assert abs(raw-a['all'][n][key]['loss'])<1e-12
    mutations=0
    for k in range(6):
        bad=copy.deepcopy(data)
        s=bad[0]['rows'][0]['scores'][0]
        if k==0: bad[-1]=bad[-2]
        if k==1: s['loss']['live']=float('nan')
        if k==2: s['top']=[0]*16
        if k==3: s['trees']['live'][0]=576
        if k==4: bad[0]['trace'][0].pop()
        if k==5: bad[0]['rows'][0]['trace'][0]['spread']+=1
        try: verify(bad)
        except AssertionError: mutations+=1
        else: raise ValueError(k)
    cross=sorted([json.loads(s) for f in range(4) for s in (ROOT/f'cross_focus_{f}.jsonl').read_text().splitlines()],key=lambda d:d['i'])
    assert [d['i'] for d in data]==[d['i'] for d in cross]
    assert all(len(d['rows'])==3 for d in cross)
    rows=[s for h in cross for s in h['rows']]
    changed=[s['changed'] for s in rows]
    X={k:np.array([s['results'][k] for s in rows]).reshape(32,3) for k in rows[0]['results']}
    ix=np.random.default_rng(73629).integers(32,size=(10000,32))
    def stat(v):
        lo,hi=np.quantile(v.mean(1)[ix].mean(1),[.025,.975])
        return [v.mean(),lo,hi]
    g0=X['coarse_coarse']-X['coarse_fine']
    g1=X['standard_coarse']-X['standard_fine']
    graph0=X['coarse_coarse']-X['standard_coarse']
    graph1=X['coarse_fine']-X['standard_fine']
    assert all(g==0 for g,c in zip(graph1.flatten(),changed) if not c)
    old=np.array([[s['scores'][1]['loss']['coarse'] for s in d['rows']] for d in data])
    new=np.array([[s['scores'][1]['loss']['standard'] for s in d['rows']] for d in data])
    diff=old-new
    Y={k:np.array([[s['scores'][0]['loss'][k]-s['scores'][1]['loss'][k] for s in d['rows']] for d in data]) for k in ('coarse','global','standard')}
    return dict(mutants=mutations,cells={k:x.mean() for k,x in X.items()},changed=sum(changed),
        same_graph_gain=float(diff.flatten()[np.logical_not(changed)].sum()/96),
        changed_graph_gain=float(diff.flatten()[changed].sum()/96),
        gate_original=stat(g0),gate_new=stat(g1),graph_original=stat(graph0),graph_new=stat(graph1),
        gate_contribution=stat((g0+g1)/2),graph_contribution=stat((graph0+graph1)/2),
        additional_over_coarse=stat(Y['standard']-Y['coarse']),additional_over_global=stat(Y['standard']-Y['global']),
        recipient_fits=sum(d['common'] for d in cross)+sum(s['cost'] for s in rows),
        seconds=sum(d['ms'] for d in cross)/1000)

if __name__=='__main__':
    print(json.dumps(main(),indent=1))
