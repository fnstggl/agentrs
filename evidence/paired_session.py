"""Local, no-network comparison on one fresh synthetic acquisition problem.

A facilitator runs this script. It asks for four row IDs at most and
16 numerical predictions, then prints a deidentified local receipt.
There is no human data in the repository. A simulated respondent is
permitted for tests only. See paired_session.md for important limits.
"""
import argparse,json,math,secrets,time
import torch
from protect import F,r,host,history,problem,foreign,generator,learned_bank,np


def world(seed):
    rng=np.random.default_rng(seed+1800)
    i=int(rng.integers(3))
    f,g=generator(seed,i)
    theta=rng.uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    u=np.array([-v[1],v[0]]) if rng.integers(2) else v
    j=int(rng.integers(2))
    a=rng.uniform(.12,.48)*rng.choice([-1,1])
    make=problem if rng.integers(2) else foreign
    x,y=make(seed+2200+j,f,g(a*u),j)
    return x,y,i,g,v


def numerical(text):
    return ' '.join(format(float(t),'.9g') for t in text)


def terminal(x,y,offers):
    print("Predict the same hidden device on 16 later inputs. Lower mean squared error wins.")
    print("The first five columns are settings. The sixth is a noisy response.")
    for row,val in zip(x,y):
        print(numerical(row),format(float(val),'.9g'))
    if len(offers):
        print("Available measurements, numbered from 0. Each can be requested once.")
        for i,row in enumerate(offers):
            print(i,numerical(row))

    def choose(used):
        while True:
            try:
                i=int(input("Choose one unused row number > "))
                if 0<=i<len(offers) and i not in used:
                    return i
            except ValueError:
                pass
            print('Choose an unused integer from 0 through 47.')

    def predict(q):
        out=[]
        for row in q:
            while True:
                try:
                    v=float(input(numerical(row)+'  prediction > '))
                    if math.isfinite(v) and abs(v)<1e6:
                        out.append(v)
                        break
                except ValueError:
                    pass
                print('Enter a finite number between -1000000 and 1000000.')
        return out

    return choose,lambda i,v:print('Measured',i,format(float(v),'.9g')),predict


def collect(x,y,budget,interface):
    if budget not in (0,4):
        raise ValueError('Use 8 or 12 total observations')
    # Copy public slices. Never hand over a view backed by hidden replies.
    choose,tell,predict=interface(x[:8].clone(),y[:8].clone(),x[8:56].clone())
    ids=[]
    for t in range(budget):
        idx=choose(tuple(ids))
        if type(idx)!=int or idx not in range(48) or idx in ids:
            raise ValueError('invalid offer')
        ids.append(idx)
        tell(idx,float(y[8+idx]))
    # Same 16 held-out items as the machine. No answers between predictions.
    values=torch.tensor(predict(x[56:72].clone()),dtype=torch.float64)
    if values.shape!=(16,) or not values.isfinite().all() or values.abs().max()>=1e6:
        raise ValueError('predictions')
    return ids,values


def machine(bank,direction,x,y,budget,force=()):
    h=host(x,y)
    p=F.Explore(direction,carry=True,force=tuple(force))
    art,tr,s=r.E.research_episode(bank,h,budget,None,policy=p)
    pred=r.E.deploy(art,h,None,None,x[56:72]).double()
    return [v['row'] for v in tr],pred,s['fits']


def session(seed,budget,interface):
    x,y,i,g,v=world(seed)
    t=time.monotonic()
    asked,answers=collect(x,y,budget,interface)
    human_s=time.monotonic()-t
    t=time.process_time()
    _,_,bank=learned_bank(seed,i)
    direction=history(seed,g,v,bank[1])[-1].direction()
    prior=time.process_time()-t
    t=time.process_time()
    ids,pred,fits=machine(bank,direction,x,y,budget)
    elapsed=time.process_time()-t
    forced,reuse,_=machine(bank,direction,x,y,budget,asked)
    assert forced==asked and len(ids)==budget and len(set(ids))==budget
    err=lambda z:float((z-y[56:72].double()).square().mean())
    return dict(kind='manual entry, identity unverified' if interface is terminal else 'simulation only',
                seed=seed,n=8+budget,queries=16,participant_rows=asked,agent_rows=ids,
                participant_mse=err(answers),agent_mse=err(pred),agent_on_participant_rows=err(reuse),
                respondent_seconds=human_s,agent_prior_labels=2144,agent_prior_cpu=prior,
                agent_fits=fits,agent_cpu=elapsed)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('observations',type=int,choices=(8,12))
    a=parser.parse_args()
    print(json.dumps(session(10000000+3000*secrets.randbelow(1000000),a.observations-8,terminal),indent=2))
