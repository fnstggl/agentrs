"""Exploratory follow-up to the motif screen. No access to judge wiring."""
from motif_trial import *
from audit_motif import read,verify
from swm2.v3gpu.repair import Repair


def run_repair(i,h,p):
    start=time.process_time()
    bank,axis=load(CACHE,START_M,i)
    _,targets,_=worlds(START_M,i)
    m=Motifs(torch.tensor(p['full']))
    out=[]
    for (x,y),control in zip(targets,h['rows']):
        ids=control['live']['ids']
        row={}
        for name,policy,forced in [('deep',Repair(m,False),ids),('trim',Repair(m,True),ids),
                                   ('active',Repair(m,True),())]:
            z=episode(bank,axis,x,y,policy,forced)
            row[name]=z
        assert row['active']['loss'][0]==row['trim']['loss'][0]
        assert row['deep']['ids']==row['trim']['ids']==ids
        out.append(row)
    return dict(i=i,rows=out,cpu=time.process_time()-start)


if __name__=='__main__':
    base=Path(__file__).parent
    d=read(sorted(base.glob('motif_?.jsonl')))
    p=read([base/'motif_practice.jsonl'])
    verify(d,p,read([base/'motif_banks.jsonl']))
    for i in map(int,sys.argv[1:]):
        print(json.dumps(run_repair(i,d[i],p[i]),separators=(',',':'),allow_nan=False),flush=True)
