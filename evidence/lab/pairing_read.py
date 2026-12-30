import json,sys
import numpy as np

def read(rows):
    rows=sorted(rows,key=lambda r:(r['seed'],r['i']))
    assert [(r['seed'],r['i']) for r in rows]==[(n,i) for n in range(83001,83009) for i in range(16)]
    result={'checked':sum(r['checked'] for r in rows),
            'cpu_s':{k:round(sum(r['work_ns'][k] for r in rows)/1e9,4) for k in rows[0]['work_ns']},
            'peak_kb':max(z['peak_kb'] for z in rows),
            'state_bytes':max(z['stored_bytes'] for z in rows)}
    rng=np.random.default_rng(919)
    samples=rng.integers(0,8,(20000,8))
    for kind in ['aligned','crossed','keep','relabel']:
        group=[z for z in rows if z['kind']==kind]
        def q(k,other=0):
            return np.array([r['quality'][k][other] for r in group],float).reshape(8,-1)/(96 if other else 16)
        def summary(x):
            means=x.mean(axis=1)
            return np.round(np.r_[x.mean(),np.quantile(means[samples].mean(1),[.025,.975])],6).tolist()
        names=group[0]['quality']
        result[kind]=dict(n=len(group),quality={k:round(q(k).mean(),6) for k in names},
            one_side={k:round(q(k,1).mean(),6) for k in names},
            gain={k:summary(q('live'+k[-2:])-q(k)) for k in names if k[-2:] in ('16','32') and not k.startswith(('live','before'))},
            later=summary(q('live32')-q('live16')),single=summary(q('before16')-q('before15')),
            corrections={k:sum(z['single'][k] for z in group) for k in ('help','hurt','reachable')},
            counts={k:sum(int(z[k]) for z in group) for k in ['covered','right_roles','changed','cut_changed']},
            live_first_diff=sum(z['actions']['live'][0]!=z['actions']['blind'][0] for z in group),
            live_seq_diff=sum(z['actions']['live']!=z['actions']['blind'] for z in group),
            at80={k:sum(z['quality'][k][0]>=13 for z in group) for k in ('live16','live32','reuse32')})
    return result

if __name__=='__main__':
    print(json.dumps(read([json.loads(s) for s in sys.stdin]),indent=1))
