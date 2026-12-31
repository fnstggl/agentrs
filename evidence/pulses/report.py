"""Compare all legal solver and sensor combinations using clean held goals."""
from math import comb,sqrt,log
import numpy as np
from .collect import read,ROOT,measure,file,host
from work.route import require,commit_once,canonical,digest
from allot.report import metric,timing

PLAN = dict(passive=['inverse'],coverage=['inverse','star'],
            variance=['inverse'],star=['inverse','star'])
CAP = ('16','frozen','cold')


def reconstruct():
    clocks,diagnostics,summary,correct,files = {},{},{},{},{}
    def source(a,b):
        p = file(a,b)
        files[p.name] = digest(p.read_bytes())
        return read(a,b)
    for b,arms in PLAN.items():
        x,ref = source('tapes',b),source('grade-oracle',b)
        clocks[b] = dict(collect=timing(r['cost'] for r in x.values()),
                oracle=timing(r['cost'] for r in ref.values()),
                actions=sum(t['bill']['32']['actions'] for t in x.values()))
        correct[b] = {k:[sum(t['caps'][str(n)]['hits'] for (_,j),t in ref.items() if j==k)
                         for n in (1,2,4,8,16,32)] for k in host.LAWS}
        for a in arms:
            fits,r = source(a,b),source('grade-'+a,b)
            clocks[b][a] = dict(fit=timing(t['cost'] for row in fits.values() for t in row['caps'].values()),
                                grade=timing(t['cost'] for t in r.values()))
            for model in next(iter(r.values()))['caps']['16']:
                tag = b+'-'+model
                require(tag not in summary,'duplicate')
                summary[tag],diagnostics[tag] = {},{}
                for k in host.LAWS:
                    keys = [key for key in r if key[1]==k]
                    rows = [[r[key]['caps'][n][model] for n in CAP] for key in keys]
                    summary[tag][k] = metric(rows)
                    if k in host.LAWS[3:]:
                        profiles = []
                        for key,scores in zip(keys,rows,strict=True):
                            truth = host.site(*key)
                            u = np.array(truth['channels'])
                            profile = []
                            for cap,i in [('16',0),('32',2)]:
                                info = fits[key]['caps'][cap]['models'][model]
                                v = np.array(info['v'])
                                delta = min(np.square(v-u).sum(),np.square(v+u).sum())
                                profile.append(dict(mode=info['kind'],distance2=int(delta),
                                       right=info['kind']==k,exact=bool(delta==0 and info['kind']==k),
                                       goal_error=scores[i]['absolute']))
                            profiles.append(profile)
                        diagnostics[tag][k] = profiles
    m = len(summary)
    M = len(host.LAWS)*(comb(m,2)+comb(2*m,2))
    points = {tag:{k:[(v-u)/10.24 for u,v in zip(summary['star-star'][k]['hits'],
               record['hits'],strict=True)] for k,record in d.items()} for tag,d in summary.items()}
    return dict(summary=summary,correct=correct,diagnostics=diagnostics,clocks=clocks,
                methods=m,M=M,radius=sqrt(2*log(40*M)/8),sources=files,
                points_minus_star=points)


if __name__=='__main__':
    r,c = measure(reconstruct)
    commit_once(ROOT/'results.json',canonical(r)+b'\n')
    print(c,r['methods'],r['M'],r['radius'])
    print(r['correct'])
    for tag,t in r['summary'].items():
        if tag.split('-')[1] in ('extended','nonlinear','star','base'):
            print(tag,*(t[k]['hits'] for k in host.LAWS[3:]),
                  [[sum(q[i]['exact'] for q in r['diagnostics'][tag][k]) for i in (0,1)]
                   for k in host.LAWS[3:]])
