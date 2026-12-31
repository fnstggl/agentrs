"""Post-hoc geometry of active and fixed probes, using measured inputs for inference."""
import numpy as np
import torch
from .collect import read,measure,ROOT
from .evidence import encode,signs,rules
from .train import restore
from . import host
from .report import plane
from lab.allot_normal import integer
from work.route import require,canonical,commit_once


def run():
    net = restore('trained',10000)
    details = []
    for b in ('blocks','challenge'):
        records = read('writer',b)
        for (g,k),row in read('tapes',b).items():
            if k not in host.LAWS[3:]:
                continue
            s = host.site(g,k)
            truth = plane(s['v'])
            direction = np.ravel(s['v']).astype(float)
            direction /= np.linalg.norm(direction)
            x,y = row['data']['x'],row['data']['y']
            goal = [host.matches(s,t) for t in x]
            data = []
            for n in (4,8,12,16,20,24,28,32):
                ids,p,info = encode(x[:n],y[:n],rules())
                j = np.argmax(info['mass'])
                z = signs(ids)
                with torch.no_grad():
                    route = net(torch.from_numpy(z)[None],torch.from_numpy(p[j])[None])[:,0].numpy()
                if n in (16,32):
                    paid = records[g,k]['caps'][str(n)]['bill']['paths']['live']
                    require(paid['directions']==route.tolist() and j==paid['rule'],'replay')
                margins = np.abs(z[-min(4,n-2):]@direction)
                a,c = info['meter']
                inferred = np.rint((np.abs(y[:n])-a)/c).clip(0,6)
                data.append(dict(n=n,rule=rules()[j],agreement=int((inferred==goal[:n]).sum()),
                    mean_margin=float(margins.mean()),angle=(route@direction).tolist(),
                    all_pairs=int((plane(integer(route[-1]))==truth).sum())))
            details.append(dict(b=b,g=g,k=k,details=data))
    return details


if __name__=='__main__':
    rows,c = measure(run)
    for b in ('blocks','challenge'):
        for k in host.LAWS[3:]:
            a = [[v for v in t['details']] for t in rows if (t['b'],t['k'])==(b,k)]
            def group(key):
                return np.array([[v[key] for v in row] for row in a])
            print(b,k,'margin',group('mean_margin').mean(0).round(3),
                  'pair',(group('all_pairs').mean(0)/65536).round(3),
                  'bad totals',(group('n')-group('agreement')).sum(0))
    print(c)
    commit_once(ROOT/'drift.json',canonical(rows)+b'\n')
