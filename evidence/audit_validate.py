"""Check paid answers and numerical interventions, including the cross-controlled question."""
from allocate_balance import *
from audit_allocate import recover


def judge(early,balanced,data):
    lock=json.loads((BASE/'allocate_lock.json').read_text())
    path,dec,cost=recover(data,lock)
    assert len(balanced)==len(early)==16
    n=0
    for i,(h,bal,src) in enumerate(zip(early,balanced,data)):
        assert h['i']==bal['i']==i and len(h['rows'])==len(bal['rows'])==4
        _,targets,_=worlds(ORIGIN_ALLOC,i)
        for row,q,b,(_,y) in zip(h['rows'],src['rows'],bal['rows'],targets):
            ref=q.get('extension',q)
            assert row['reused']==(row['live']['row']==row['fixed']['row'])
            if row['reused']:
                assert row['live']==row['fixed']
            n+=2-int(row['reused'])
            assert row['fixed']['row']==ref['ids'][-1] and b['ids']==ref['ids'][:3]
            for k in ['live','fixed']:
                z=row[k]
                assert z['start']==b['loss11'] and z['fits']==284192 and 1<=z['distinct']<=8
                assert 0<=z['row']<48 and z['row'] not in b['ids']
                a,c,e=z['forecasts']
                assert np.isfinite([a,c,e]).all() and abs(a-e-float(y[z['row']+8]))<2.e-6
                assert all(0<=z[key]<np.inf for key in ('start','held','final','half','drift'))
                # MSE of the equal prediction mixture is exactly the average
                # individual MSE minus one quarter of prediction disagreement.
                assert abs(z['half']-(z['held']+z['final'])/2+z['drift']/4)<2.e-6
    def get(k,v):
        return np.array([[q[k][v] for q in h['rows']] for h in early])
    def delta(y):
        return stat(y.mean(1))
    base=path[:,:,4]
    f=get('fixed','final')
    l=get('live','final')
    old=get('live','held')
    late=get('live','start')
    total=base-l
    z=total.mean(1)
    return dict(mean={k:float(v.mean()) for k,v in dict(original=base,earlier_same_rows=f,earlier_live=l,
                       frozen11_new_readout=old,eleven=late,half=get('live','half')).items()},
                live_over_original=delta(total),schedule=delta(base-f),question=delta(f-l),
                live_over_eleven=delta(late-l),reselect_over_refit=delta(old-l),
                new_versus_nine=delta(path[:,:,1]-l),
                above_point_one=[int((v>.1).sum()) for v in (base,f,l,old)],
                different_final_questions=n-64,
                over_original_by_slot=total.mean(0).tolist(),by_history=z.tolist(),
                harmful_cases=[dict(i=int(i),slot=int(j),base=float(base[i,j]),early=float(l[i,j]),
                                    fixed=float(f[i,j]),held=float(old[i,j]))
                               for i,j in np.argwhere(base-path[:,:,1]>.1)],
                harmful_now=int((l-path[:,:,1]>.1).sum()),fits=n*284192,
                cpu=sum(h['cpu'] for h in early),practice_cpu=sum(h['practice_cpu'] for h in early))


if __name__=='__main__':
    fetch=lambda name:read([BASE/name])
    print(json.dumps(judge(fetch('validate_rows.jsonl'),fetch('balanced_rows.jsonl'),
                           fetch('allocate.jsonl')),indent=1,allow_nan=False))
