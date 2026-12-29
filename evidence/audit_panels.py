"""Read-only verification using plain saved measurements. Python stdlib only."""
import sys,json,math,statistics as stats
from pathlib import Path
from collections import Counter

def load(files):
    return [json.loads(line) for p in files for line in Path(p).read_text().splitlines()]


def reconcile(d,origin):
    assert [b['i'] for b in d]==list(range(12))
    for i,b in enumerate(d):
        assert b['seed']==origin+i*3000
        assert [(r['mode'],r['j']) for r in b['rows']]==[(k,j) for j in (0,1) for k in ('related','changed')]
    return [r for b in d for r in b['rows']]


def contrast(v):
    return [stats.mean(v),sum(x>0 for x in v),stats.mean(sorted(v)[:-1]),stats.mean(sorted(v)[1:])]


def report_repair(data,report):
    rows=reconcile(data,2629000)
    for row in rows:
        a=row['arms']
        assert set(a)=={'soft','narrow','uniform','replay','open'}
        for k,b in a.items():
            ids=[v[0] for v in b['path']]
            assert len(set(ids))==len(ids)==24 and 0<=min(ids)<=max(ids)<48
            assert b['fits']==7*61600+25*4000 and b['proposals']==61600+7*4000
            assert b['refreshes']==7 and len(b['loss'])==5
            assert all(math.isfinite(x) and x>=0 for x in b['loss'])
            assert all(0<=v[4]<=1.00001 for v in b['path'])
        assert a['open']['first']==a['soft']['first']
        assert a['open']['path'][0]==a['soft']['path'][0]
        assert a['open']['loss'][0]==a['soft']['loss'][0]
    out={'fits':sum(b['fits'] for r in rows for b in r['arms'].values())}
    for mode in ('related','changed','pooled'):
        pick=lambda q:mode=='pooled' or q['mode']==mode
        sub=[r['arms'] for r in rows if pick(r)]
        s=out[mode]={}
        for k in sub[0]:
            gaps=[stats.mean(q['arms'][k]['loss'][-1]-q['arms']['soft']['loss'][-1] for q in b['rows'] if pick(q)) for b in data]
            raw=[z[k]['loss'] for z in sub]
            v=[stats.mean(t) for t in zip(*raw)]
            ref=report[mode][k]
            assert abs(stats.mean(gaps)-ref['vs_soft'][-1][0])<1e-6
            assert max(abs(x-y) for x,y in zip(ref['curve'],v))<1e-10
            s[k]={'delta':contrast(gaps),'under_05':[sum(x<=.05 for x in t) for t in zip(*raw)],
                  'tail_10':sum(t[-1]>.1 for t in raw)}
        s['soft_prior_mass_final']=stats.mean(z['soft']['path'][-1][4] for z in sub)
        s['moved_inputs_or_ops']=sum(z['soft']['first'][0]!=z['soft']['last'][0] for z in sub)
        s['moved_boundary']=sum(z['soft']['first'][2]!=z['soft']['last'][2] for z in sub)
    return out


def report_child(data,report,picks):
    rows=reconcile(data,3124000)
    m={(i,k,v,a):list(map(int,seq)) for i,k,v,a,seq in picks}
    assert len(m)==len(picks)==4*11*2*2
    fits=lambda j:61600*(1+j//4)+4000*(j+1)
    for j,r in enumerate(rows):
        assert len(set(r['ids']))==len(r['ids'])==len(r['features'])==8
        assert min(r['ids'])>=0 and max(r['ids'])<48
        assert len(r['loss'])==9 and all(len(x)==14 and x[0]==i for i,x in enumerate(r['features']))
        assert r['fits']==fits(8) and r['live_fits']==fits(r['live'])
        assert r['live']==m[j//4%4,'self3','child',('linear','hidden')[r['j']]][j]
    out={'fits':sum(r['fits']+r['live_fits'] for r in rows)}
    assert out['fits']==report['panel_fits']
    for view in ('direct','child'):
        for arch in ('linear','hidden'):
            name=view+'_'+arch
            s=out[name]={}
            for k,ref in report[name].items():
                delta=[]
                paid=[]
                different=0
                all_scores=[]
                for i in range(4):
                    assert m[i,'self1',view,arch]==m[i,'fixed_teacher1',view,arch]
                    if k=='threshold':
                        plan=[next((j for j,x in enumerate(r['features']) if x[1]<.003),8) for r in rows]
                    elif k.startswith('constant'):
                        plan=[int(k[-1])]*48
                    elif k.startswith('skip_'):
                        plan=m[i,k[5:],'direct',arch]
                    else:
                        plan=m[i,k,view,arch]
                    assert len(plan)==48 and all(0<=v<=8 for v in plan)
                    live=m[i,'self3',view,arch]
                    for j,(n,u) in enumerate(zip(plan,live)):
                        err=rows[j]['loss']
                        paid.append(n)
                        different+=int(n!=u)
                        delta.append(err[n]-err[u]+.003*(n-u))
                        all_scores.append([err[n]+.003*n,err[n],n,fits(n)])
                    assert abs(stats.mean(delta[-48:])-ref['by_start'][i])<1e-8
                assert different==ref['different']
                assert max(abs(stats.mean(t)-q) for t,q in zip(zip(*all_scores),ref['means']))<1e-7
                group=[stats.mean(delta[i*48+j*4+q] for i in range(4) for q in range(4)) for j in range(12)]
                assert abs(stats.mean(group)-ref['gap'][0])<1e-6
                s[k]=dict(delta=contrast(group),buys=dict(sorted(Counter(paid).items())))
    return out


if __name__=='__main__':
    fn=sys.argv[1]
    report=json.loads(Path('evidence/'+fn+'_panel.json').read_text())
    data=load(sys.argv[2:])
    out=report_repair(data,report) if fn=='refine' else report_child(data,report,load(['evidence/decisions.jsonl']))
    print(json.dumps(out,indent=1))
