"""Hold the proposal layout fixed and change only the training history."""
import sys,json,time
from pathlib import Path
from protect import F,history,problem,foreign,generator,learned_bank,solve,np,paired


def run(i,src):
    start=time.process_time()
    seed=4170000+i*3000
    assert i==src['i'] and seed==src['seed']
    f,g=generator(seed,i)
    _,_,bank=learned_bank(seed,i)
    rng=np.random.default_rng(seed+1800)
    theta=rng.uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    u=np.array([-v[1],v[0]])
    mem=history(seed,g,v,bank[1])
    foil=history(seed,g,u,bank[1])
    replay=history(seed,g,v,bank[1],True)
    directions=dict(saved=mem[-1].direction(),swapped=foil[-1].direction(),
                    replay=replay[-1].direction())
    practice=time.process_time()-start
    rows=[]
    for j in range(2):
        a=rng.choice([-1,1])*rng.uniform(.12,.48)
        for mode,axis in [('related',v),('changed',u)]:
            x,y=(foreign if (i+j)%2 else problem)(seed+2200+j,f,g(a*axis),j)
            arms={k:solve(bank,x,y,F.Explore(d,carry=True)) for k,d in directions.items()}
            old=src['rows'][len(rows)]['arms']['saved']
            assert all(old[k]==json.loads(json.dumps(value)) for k,value in arms['saved'].items() if k!='cpu')
            rows.append(dict(mode=mode,j=j,arms=arms))
    return dict(i=i,seed=seed,dirs={k:d.tolist() for k,d in directions.items()},
                practice=practice,cpu=time.process_time()-start,rows=rows)


def summarize(data):
    assert [b['i'] for b in data]==list(range(12))
    out=dict(cpu=sum(b['cpu'] for b in data),practice=sum(b['practice'] for b in data),
             fits=sum(a['fits'] for b in data for r in b['rows'] for a in r['arms'].values()))
    for k in ('related','changed','all'):
        d=out[k]={}
        tab=lambda name:np.array([[r['arms'][name]['loss'] for r in b['rows'] if k=='all' or r['mode']==k] for b in data])
        for name in ('saved','swapped','replay'):
            diff=(tab(name)-tab('saved')).mean(1)
            d[name]=dict(mse=float(tab(name).mean()),gap=paired(diff),wins=int((diff>0).sum()))
    # Both sides contribute equally. Appropriate experience is swapped
    # in the changed condition. The unit remains a complete history.
    gap=np.array([[ (r['arms']['swapped']['loss']-r['arms']['saved']['loss'])*(1 if r['mode']=='related' else -1)
                    for r in b['rows']] for b in data]).mean(1)
    out['matched_advantage']=paired(gap)
    out['leave_best_out']=float(np.sort(gap)[:-1].mean())
    out['positive']=int((gap>0).sum())
    return out


if __name__=='__main__':
    def read(files):
        return [json.loads(l) for f in files for l in Path(f).read_text().splitlines()]
    if sys.argv[1]=='read':
        print(json.dumps(summarize(read(sys.argv[2:])),indent=2))
    else:
        src=read(sorted(Path('evidence').glob('protected_?.jsonl')))
        for i in map(int,sys.argv[1:]):
            print(json.dumps(run(i,src[i]),separators=(',',':')),flush=True)
