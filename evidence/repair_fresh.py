"""Fresh histories for one-error screening. No truth annotations passed to solver."""
from motif_trial import *
from swm2.v3gpu.repair import Repair


START_R=18674000
def batch(i,p):
    t=time.process_time()
    assert p['seed']==START_R+3000*i and p['i']==i
    bank,axis=load(CACHE,START_R,i)
    _,targets,_=worlds(START_R,i)
    m=Motifs(torch.tensor(p['full']))
    arms={'original':m,'repair':Repair(m,True),'deep':Repair(m,False),
          'flat':Repair(Motifs.empty(),True),'repeat':Repair(Motifs(torch.tensor(p['repeat'])),True)}
    rows=[]
    for x,y in targets:
        row={k:episode(bank,axis,x,y,policy) for k,policy in arms.items()}
        rows.append(row)
    return dict(i=i,seed=p['seed'],rows=rows,cpu=time.process_time()-t)


if __name__=='__main__':
    if sys.argv[1]=='fit':
        get=lambda i:infer(i,START_R)
    elif sys.argv[1]=='test':
        data=[json.loads(s) for s in Path(__file__).with_name('repair_practice.jsonl').read_text().splitlines()]
        assert len(data)==16
        get=lambda i:batch(i,data[i])
    else:
        raise ValueError('fit or test')
    for i in map(int,sys.argv[2:]):
        print(json.dumps(get(i),separators=(',',':'),allow_nan=False),flush=True)
