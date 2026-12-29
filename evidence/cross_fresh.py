"""Cross purchases between the repaired learner and its flat-memory control."""
from repair_fresh import *
from audit_fresh import read,check


def run(i,h,p):
    bank,axis=load(CACHE,START_R,i)
    _,targets,_=worlds(START_R,i)
    mem=Repair(Motifs(torch.tensor(p['full'])),True)
    flat=Repair(Motifs.empty(),True)
    rows=[]
    for (x,y),row in zip(targets,h['rows']):
        z={}
        for key,policy,other,own in [('joint_on_flat',mem,'flat','repair'),('flat_on_joint',flat,'repair','flat')]:
            if row[own]['ids']==row[other]['ids']:
                rec=dict(row[own],cpu=0.,grade_cpu=0.,fits=0)
            else:
                rec=episode(bank,axis,x,y,policy,row[other]['ids'])
            assert rec['ids']==row[other]['ids'] and rec['loss'][0]==row[own]['loss'][0]
            z[key]=rec
        rows.append(z)
    return dict(i=i,rows=rows)


if __name__=='__main__':
    base=Path(__file__).parent
    d=read(sorted(base.glob('fresh_?.jsonl')))
    p=read([base/'repair_practice.jsonl'])
    check(d,p,read([base/'repair_banks.jsonl']))
    for i in map(int,sys.argv[1:]):
        print(json.dumps(run(i,d[i],p[i]),separators=(',',':'),allow_nan=False),flush=True)
