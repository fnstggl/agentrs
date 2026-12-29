"""Only paired comparisons on the same 80 development recipients."""
from audit_weave import *

def summary_cut(data,main,reset):
    assert len(data)==len(main)==len(reset)==20
    for i,(h,s,t) in enumerate(zip(data,main,reset)):
        assert h['i']==s['i']==t['i']==i and len(h['rows'])==4
        for x,y,z in zip(h['rows'],s['rows'],t['rows']):
            assert x['live']==y['live']['loss'][-1] and x['cut']==z['fresh']
    cols={k:np.array([[r[k] for r in h['rows']] for h in data]) for k in data[0]['rows'][0]}
    ix=np.random.default_rng(422).integers(20,size=(5000,20))
    def gain(d):
        v=d.mean(1)
        return dict(mean=float(v.mean()),interval=np.quantile(v[ix].mean(1),[.025,.975]).tolist(),
                    positive=int((d>1e-6).sum()),negative=int((d < -1e-6).sum()),omit=float(np.sort(v)[:-1].mean()))
    return dict(cpu=sum(h['cpu'] for h in data),
                comparisons={k+' minus '+q:gain(cols[k]-cols[q]) for k,q in (
                    ('cut','live'),('shuffle','live'),('cut','shuffle'),('live','rescue'),
                    ('shuffle','shuffle_rescue'),('shuffle_rescue','rescue'))},
                means={k:float(z.mean()) for k,z in cols.items()},above={k:int((z>.1).sum()) for k,z in cols.items()})


if __name__=='__main__':
    base=Path(__file__).parent
    print(json.dumps(summary_cut(read(sys.argv[1:]),read(sorted(base.glob('weave_?.jsonl'))),
                                 read(sorted(base.glob('resetw_?.jsonl')))),indent=1,allow_nan=False))
