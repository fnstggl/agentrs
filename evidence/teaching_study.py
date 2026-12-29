"""Frozen editor and next-editor tests on actual program acquisition."""
import glob, json, time, sys, hashlib
from dataclasses import replace
import numpy as np
import torch
from refine_study import F,history,problem,generator,learned_bank,host,r,key,A,paired
from learn_stop import read,arrays,PRICE
from stop_traces import Recorder
from swm2.v3gpu import selfteach as S


def digest(w):
    return hashlib.sha256(w.detach().numpy().tobytes()).hexdigest()


def archives():
    a,b=[read(*sorted(glob.glob('evidence/stop_'+p+'_?.jsonl'))) for p in ('train','eval')]
    assert [g['seed'] for g in a]==[1376000+i*2000 for i in range(6)]
    assert [g['seed'] for g in b]==[1542000+i*2000 for i in range(12)]
    x,_=arrays([r for g in a for r in g['rows']])
    log=lambda x:x.clamp_min(1e-5).log()
    m=log(x).mean((0,1))
    s=log(x).std((0,1)).clamp_min(.1)
    norm=lambda x:((log(x)-m)/s).clamp(-4,4)
    def pack(block):
        x,y=arrays(block['rows'])
        return norm(x),y+PRICE*torch.arange(9)
    return list(map(pack,a)),list(map(pack,b[:6])),list(map(pack,b[6:])),norm


def freeze():
    t=time.process_time()
    dev,transfer,recipient,norm=archives()
    models={}
    records=[]
    for k in range(4):
        base=3791000+1000*k
        editors=S.descendants(dev,base)
        for name,teacher in editors.items():
            # Every transfer starts with the same fresh, untrained editor.
            student=S.initial(torch.Generator().manual_seed(base+20))
            next_editor=S.train(teacher,student,transfer,base+21,10)
            records.append([k,name,digest(teacher),digest(next_editor)])
            for view,editor in [('direct',teacher),('child',next_editor)]:
                for arch in ('linear','hidden'):
                    rng=torch.Generator().manual_seed(base+31)
                    w=S.fit(editor,*[torch.cat(z) for z in zip(*recipient)],rng,hidden=arch=='hidden')
                    models[(k,name,view,arch)]=w.detach()
                    records[-1].append(digest(w))
    for key_,w in models.items():
        if key_[1]=='self1':
            assert torch.equal(w,models[(key_[0],'fixed_teacher1',*key_[2:])])
        assert w.isfinite().all()
    return models,norm,dict(records=records,cpu=time.process_time()-t)


def cost(art,x,y,h,n):
    b=A.Host(h.X[:n],h.y[:n],h.offers,None)
    pred=r.E.deploy(art,b,None,None,x[56:])
    return round(float((pred-y[56:]).square().mean()),8)


def play(x,y,bank,v,rule=None):
    recorder=Recorder(rule)
    h=host(x,y)
    p,t,s=r.E.research_episode(bank,h,8,None,policy=F.Explore(v,controller=recorder))
    # Score all prefixes only after this episode ends.
    programs=[q['before'] for q in t]+[p]
    return dict(ids=[q['row'] for q in t],features=recorder.rows,
        loss=[cost(a,x,y,h,8+j) for j,a in enumerate(programs)],
        fits=s['fits'],program=key(p))


def test(i,models,norm):
    seed=3124000+i*3000
    t=time.process_time()
    f,change=generator(seed,i)
    _,_,bank=learned_bank(seed,i)
    rng=np.random.default_rng(seed+1800)
    theta=rng.uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    direction=history(seed,change,v,bank[1])[-1].direction()
    practice=time.process_time()-t
    rows=[]
    for j in range(2):
        a=rng.choice([-1,1])*rng.uniform(.12,.48)
        for mode,u in [('related',v),('changed',np.array([-v[1],v[0]]))]:
            x,y=problem(seed+2200+j,f,change(a*u),j)
            row=play(x,y,bank,direction)
            assert len(row['features'])==8
            # Verify a real, purchase-limited call rather than relying on
            # a simulated prefix. Rotate starts and recipient architecture.
            actual=(i%4,'self3','child',['linear','hidden'][j])
            w=models[actual]
            rule=lambda signal:float(S.values(w,norm(torch.tensor(signal))))<=0
            live=play(x,y,bank,direction,rule)
            m=len(live['ids'])
            assert live['loss']==row['loss'][:m+1] and live['ids']==row['ids'][:m]
            assert live['features']==row['features'][:min(m+1,8)]
            row.update(mode=mode,j=j,live=m,live_fits=live['fits'],live_program=live['program'])
            rows.append(row)
    return dict(i=i,seed=seed,practice=practice,cpu=time.process_time()-t,rows=rows)


def stop(w,x):
    logits=S.values(w,x)
    return torch.where(logits<=0,torch.arange(8),8).amin(-1).numpy()


def judge(data,models,norm):
    assert [q['i'] for q in data]==list(range(12))
    rows=[r for q in data for r in q['rows']]
    a,b=arrays(rows)
    x=norm(a)
    y=np.array([r['loss'] for r in rows])
    schedule={k:stop(w,x) for k,w in models.items()}
    for idx,row in enumerate(rows):
        who=(idx//4%4,'self3','child',['linear','hidden'][row['j']])
        assert schedule[who][idx]==row['live']
    def stats(m):
        loss=y[np.arange(len(y)),m]
        # At 0 purchases we have still paid for the initial proposal pass.
        fits=61600*(1+m//4)+4000*(m+1)
        return loss+PRICE*m,loss,m,fits
    def mean(z):
        return [float(v.mean()) for v in z]
    result=dict(cpu=sum(q['cpu'] for q in data),practice=sum(q['practice'] for q in data),
                panel_fits=sum(r['fits']+r['live_fits'] for r in rows),
                live_counts=[r['live'] for r in rows])
    controls={'threshold':torch.where(a[:,:,1]<.003,torch.arange(8),8).amin(-1).numpy(),
              **{'constant'+str(j):np.full(len(rows),j) for j in (0,2,4,8)}}
    result['controls']={k:mean(stats(m)) for k,m in controls.items()}
    for arch in ['linear','hidden']:
        for view in ['direct','child']:
            def methods(name):
                return np.stack([stats(schedule[i,name,view,arch]) for i in range(4)])
            test=methods('self3')
            table=result[view+'_'+arch]={}
            for name in [k[1] for k in models if k[0]==0 and k[2:]==(view,arch)]+list(controls)+(['skip_adam','skip_I0'] if view=='child' else []):
                if name.startswith('skip_'):
                    ref=np.stack([stats(schedule[i,name[5:],'direct',arch]) for i in range(4)])
                else:
                    ref=methods(name) if name not in controls else np.stack([stats(controls[name])]*4)
                gap=ref[:,0]-test[:,0]
                table[name]=dict(means=mean(ref.mean(0)),by_start=gap.mean(1).tolist(),
                    gap=paired(gap.mean(0).reshape(12,4).mean(1)),
                    different=int((ref[:,2]!=test[:,2]).sum()))
    return result


if __name__=='__main__':
    models,norm,out=freeze()
    if sys.argv[1]=='freeze':
        print(json.dumps(out,indent=1))
    else:
        assert json.load(open('evidence/teaching_lock.json'))['records']==out['records']
        print('repeated freeze cpu',out['cpu'],file=sys.stderr)
        if sys.argv[1]=='read':
            print(json.dumps(judge(read(*sys.argv[2:]),models,norm),indent=2,allow_nan=False))
        else:
            for i in map(int,sys.argv[1:]):
                print(json.dumps(test(i,models,norm),separators=(',',':'),allow_nan=False),flush=True)
