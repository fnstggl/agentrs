"""Account separately for the solver state and for changing the last search."""
from audit_weave import *

def reset_summary(rows,main):
    assert len(rows)==len(main)==20
    for i,(h,s) in enumerate(zip(rows,main)):
        assert h['i']==s['i']==i and len(h['rows'])==4
        for a,b in zip(h['rows'],s['rows']):
            for x,y in [('live','live'),('four','four'),('ring124','restart')]:
                assert a[x]==b[y]['loss'][-1]
    values={k:np.array([[r[k] for r in h['rows']] for h in rows]) for k in rows[0]['rows'][0]}
    ix=np.random.default_rng(422).integers(20,size=(5000,20))
    def score(a):
        z=a.mean(1)
        return [float(z.mean()),*np.quantile(z[ix].mean(1),[.025,.975]).tolist()]
    return dict(cpu=sum(h['cpu'] for h in rows),same_loss=int((values['live']==values['fresh']).sum()),
                same_graphs=int(values['same_trees'].sum()),
                mean={k:float(v.mean()) for k,v in values.items()},
                gains={k+' minus '+j:score(values[k]-values[j]) for k,j in [
                    ('fresh','live'),('all32','fresh'),('ring124','ring32'),('ring124','all124'),
                    ('ring32','all32'),('all124','all32'),('fresh','four_purchases'),('four_purchases','four')]},
                worst={k:float(v[6,2]) for k,v in values.items()})


if __name__=='__main__':
    base=Path(__file__).parent
    print(json.dumps(reset_summary(read(sys.argv[1:]),read(sorted(base.glob('weave_?.jsonl')))),indent=1,allow_nan=False))
