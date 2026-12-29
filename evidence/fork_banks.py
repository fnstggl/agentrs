"""Make only training operations. Cache local arrays to amortize paired tests."""
import json,sys,time
from pathlib import Path
from edit_study import generator,history,learned_bank,np,torch,A
from swm2.v3gpu import branch as B


def produce(origin,i,path):
    t=time.process_time()
    seed=origin+3000*i
    _,g=generator(seed,i)
    _,_,bank=learned_bank(seed,i)
    theta=np.random.default_rng(seed+1800).uniform(0,np.pi)
    v=np.array([np.cos(theta),np.sin(theta)])
    axis=history(seed,g,v,bank[1])[-1].direction()
    one,two=bank
    np.savez(path,seed=seed,w=one.weights.numpy(),s=one.oscillating.numpy(),
             v=two.weights.numpy(),sharp=float(two.sharp),axis=axis.numpy())
    return dict(i=i,seed=seed,cpu=time.process_time()-t)


def load(directory,origin,i):
    seed=origin+3000*i
    with np.load(Path(directory)/f'bank_{seed}.npz',allow_pickle=False) as f:
        assert int(f['seed'])==seed
        first=A.Bank(torch.tensor(f['w']),torch.tensor(f['s']))
        second=B.Piece(torch.tensor(f['v']),float(f['sharp']))
        return (first,second),torch.tensor(f['axis'])


if __name__=='__main__':
    d=Path(sys.argv[1])
    d.mkdir(exist_ok=True)
    start=int(sys.argv[2])
    for j in map(int,sys.argv[3:]):
        path=d/f'bank_{start+3000*j}.npz'
        if path.exists():
            raise FileExistsError(path)
        rec=produce(start,j,path)
        load(d,start,j)
        print(json.dumps(rec),flush=True)
