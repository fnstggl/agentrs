from audit_fresh import *
from repair_fresh import worlds,START_R


def audit(data,main):
    assert len(data)==len(main)==16
    count=0
    sec=0.
    for i,(d,h) in enumerate(zip(data,main)):
        assert d['i']==h['i']==i and len(d['rows'])==4
        _,targets,_=worlds(START_R,i)
        for (x,y),row,prev in zip(targets,d['rows'],h['rows']):
            for name,other,own in [('joint_on_flat','flat','repair'),('flat_on_joint','repair','flat')]:
                r=row[name]
                assert len(r['loss'])==5 and np.isfinite(r['loss']).all()
                assert r['loss'][0]==prev[own]['loss'][0] and r['ids']==prev[other]['ids']
                same=prev[other]['ids']==prev[own]['ids']
                assert r['fits']==(0 if same else 284192)
                if same:
                    assert r['loss']==prev[own]['loss']
                count+=int(not same)
                sec+=r['cpu']+r['grade_cpu']
            for r in [*row.values(),*prev.values()]:
                assert len(r['trace'])==len(r['ids'])==4
                for j,(p,alt,e) in zip(r['ids'],r['trace']):
                    assert abs(p-e-float(y[j+8]))<2.e-6
    def pull(s,k):
        return np.array([[r[k]['loss'] for r in g['rows']] for g in s])
    jf=pull(data,'joint_on_flat')
    fj=pull(data,'flat_on_joint')
    jj=pull(main,'repair')
    ff=pull(main,'flat')
    ix=np.random.default_rng(451).integers(16,size=(5000,16))
    def interval(z):
        x=z.reshape(16,-1).mean(1)
        return [float(x.mean()),*np.quantile(x[ix].mean(1),[.025,.975]).tolist()]
    view=lambda z:dict(avg=interval(z),end=interval(z[:,:,-1]),after=interval(z[:,:,1:]))
    interpretation=.5*((ff-jf)+(fj-jj))
    choice=.5*((ff-fj)+(jf-jj))
    assert np.allclose(interpretation+choice,ff-jj,atol=1.e-12,rtol=0)
    return dict(cpu=sec,episodes=count,means={k:float(a.mean()) for k,a in [('ff',ff),('fj',fj),('jf',jf),('jj',jj)]},
                interpretation=view(interpretation),choice=view(choice),interpret_on_flat=view(ff-jf),
                interpret_on_joint=view(fj-jj),choose_on_flat=view(ff-fj),choose_on_joint=view(jf-jj))


if __name__=='__main__':
    base=Path(__file__).parent
    d=read(sorted(base.glob('fresh_?.jsonl')))
    check(d,read([base/'repair_practice.jsonl']),read([base/'repair_banks.jsonl']))
    print(json.dumps(audit(read(sys.argv[1:]),d),indent=1,allow_nan=False))
