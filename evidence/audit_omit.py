"""Post hoc causal decomposition on the alternatives development histories."""
from audit_alternatives import read,root,boot,np,json
ids=['hard','repair','drop','softDrop','trim','freeze']
def audit():
    prev=read()
    H=[json.loads(s) for k in range(6) for s in (root/f'omit_{k}.jsonl').read_text().splitlines()]
    assert [h['i'] for h in H]==[h['i'] for h in prev]
    for h,p in zip(H,prev):
        assert list(h['out'])==ids
        for k in ids:
            assert len(h['out'][k])==2
            for b,v in enumerate(h['out'][k]):
                if k in ('hard','repair'):
                    q=p['out']['full'][b]['own'] if k=='hard' else p['out']['repair'][b]['fixed']
                    assert q['tree']==v['tree']
                    np.testing.assert_allclose(q['loss'],v['loss'],rtol=0,atol=1e-10)
    component=np.array([[h['errors'][a] for h in H] for a in ids])
    x=np.array([[[v['loss']+v['frozen'] for v in h['out'][a]] for h in H] for a in ids]).mean(2)
    x=np.concatenate([x,component[:,:,None]],axis=2)
    assert np.isfinite(x).all() and x.shape==(6,96,5)
    pair=boot(96,31768)
    out={'order':['reselected12','reselected32','original_tree12','original_tree32','component'],'splits':sum(h['split'] for h in H),
         'mean':{a:r.mean(0).tolist() for a,r in zip(ids,x)},'contrasts':{}}
    for i in [0,2,3,4,5]:
        out['contrasts'][ids[i]+' minus repair']=[pair(d) for d in (x[i]-x[1]).T]
    out['contrasts']['repair original tree minus reselected']=[pair(d) for d in (x[1,:,2:4]-x[1,:,:2]).T]
    obs=[json.loads(s) for s in (root/'attribution.jsonl').read_text().splitlines()]
    assert [(h['i'],h['split']) for h in H]==[(r['i'],r['split']) for r in obs]
    obs=[r for r in obs if r['split']]
    out['orientation_min_abs']=min(abs(r['cosine']) for r in obs)
    out['misassignment']={}
    for name,n in [('first',96),('active',32)]:
        sums=np.array([r[name] for r in obs]).sum(0)
        assert np.logical_and(0<=sums,sums<=n*len(obs)).all()
        out['misassignment'][name]=dict(rows=len(obs)*n,hard=int(sums[0]),after=int(sums[1]),wrong_mass=float(sums[2]))
    cross=[json.loads(s) for s in (root/'cross_omit.jsonl').read_text().splitlines()]
    assert [r['i'] for r in cross]==[h['i'] for h in H]
    oldexec=np.array([r['loss'] for r in cross])
    assert oldexec.shape==(96,2,2) and np.isfinite(oldexec).all()
    def tree(h,b,a):
        return h['out'][a][b]['tree']
    def structure(t):
        return t%4 if isinstance(t,int) else [t[0],structure(t[1]),structure(t[2])]
    from audit_lag import lags
    out['changes']={}
    for j,h in enumerate(H):
        for b in range(2):
            u,v=tree(h,b,'hard'),tree(h,b,'repair')
            if u==v:
                np.testing.assert_allclose(oldexec[j,b],h['out']['hard'][b]['loss'],rtol=0,atol=1e-9)
                oldexec[j,b]=h['out']['hard'][b]['loss']
                continue
            key=('structure' if structure(u)!=structure(v) else '')+('lags' if lags(u)!=lags(v) else '')
            r=out['changes'].setdefault(key,dict(count=0,gain12=0.,gain32=0.,changes_to_correct=0,changes_from_correct=0))
            r['count']+=1
            r['changes_to_correct']+=int(lags(u)!=prev[j]['lag'][b] and lags(v)==prev[j]['lag'][b])
            r['changes_from_correct']+=int(lags(v)!=prev[j]['lag'][b] and lags(u)==prev[j]['lag'][b])
            for i,name in enumerate(('gain12','gain32')):
                r[name]+=(h['out']['hard'][b]['loss'][i]-oldexec[j,b,i])/192
    oldexec=oldexec.mean(1)
    out['repaired_decision_original_execution']=oldexec.mean(0).tolist()
    out['contrasts']['decision benefit under original execution']=[pair(d) for d in (x[0,:,:2]-oldexec).T]
    out['contrasts']['execution benefit under repaired decision']=[pair(d) for d in (oldexec-x[1,:,:2]).T]
    out['contrasts']['interaction']=[pair(d) for d in (x[1,:,2:4]-x[1,:,:2]-x[0,:,:2]+oldexec).T]
    out['different_tree']=sum(h['out']['hard'][b]['tree']!=h['out']['repair'][b]['tree'] for h in H for b in range(2))
    return out
if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
