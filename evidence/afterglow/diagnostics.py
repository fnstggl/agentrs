"""Cold reconstruction, reuse, targeted interventions and multi-request service."""
from .records import read,commit_once,pack,path,RULES,FIRST,require,total
from .results import mean,compare


def report():
    z={}
    tests={}
    for stage,base in [('late','true'),('reuse','absent'),('cuts','original'),('service','warm')]:
        members=read(stage)
        cases={}
        charges={}
        for row in members.values():
            for m,v in row['arms'].items():
                if stage=='service':
                    charges.setdefault(m,[]).append(v['32']['cumulative'])
                elif stage=='cuts':
                    charges.setdefault(m,[]).append(total(v['charge'],*(q['fee']for q in v['scores'].values())))
                else:
                    charges.setdefault(m,[]).append(total(v['charge'],v['score']['fee']))
        for k in RULES:
            r=[members[g,k]for g in range(FIRST,FIRST+8)]
            a={}
            for m in r[0]['arms']:
                u=[v['arms'][m]for v in r]
                if stage=='service':
                    scores={n:[d[n]['score']for d in u] for n in u[0]}
                elif stage=='cuts':
                    scores={n:[d['scores'][n] for d in u]for n in ('16','32')}
                else:
                    scores={'end':[d['score']for d in u]}
                a[m]={n:dict(scores=[q['q']for q in qs],q=mean([q['q']for q in qs]),
                             failed=sum(not q['ok']for q in qs),
                             solved=sum(q['q']>=.90 for q in qs)) for n,qs in scores.items()}
            for m,rows in a.items():
                for n,v in rows.items():
                    if m!=base:
                        tests['/'.join([stage,k,m,n])]=compare(a[base][n]['scores'],v['scores'])
                    if stage=='reuse' and m not in ('intact','absent'):
                        tests['/'.join([stage,k,m,'intact'])]=compare(a['intact']['end']['scores'],v['scores'])
            cases[k]=a
        v=dict(cases=cases,work={m:total(*costs)for m,costs in charges.items()})
        if stage=='service':
            buyer=total(*(row['buy']for row in members.values()))
            v['buyer']=buyer
            v['storage']={m:max(u['work']['bytes']for r in members.values()
                                 for u in r['arms'][m].values())for m in charges}
            v['reuse']={m:sum(u['work']['reason']=='reuse'for r in members.values()
                              for u in r['arms'][m].values())for m in charges}
            v['saving']={m:1-(buyer['cpu']+v['work']['warm']['cpu'])/(buyer['cpu']+v['work'][m]['cpu'])
                         for m in charges}
        if stage=='late':
            v['buyer']={k:total(*(r['tapes'][k]['cost']for r in members.values()))
                        for k in next(iter(members.values()))['tapes']}
            v['onset']={k:[[r['twin'],r['first']] for (g,j),r in members.items() if j==k]for k in RULES}
        if stage=='reuse':
            v['buyer']=total(*(r['tape']['cost']for r in members.values()))
            v['donor']={k:total(*(r['source'][k]for r in members.values()))for k in ('buy','fit','head','stripping')}
            v['bytes']=sum(r['source']['bytes']for r in members.values())
        v['grades']=8*sum(len(w)for u in cases.values()for w in u.values())
        v['failed']=sum(q['failed']for u in cases.values()for w in u.values()for q in w.values())
        if stage=='late':
            v['grades']+=40
            v['failed']+=sum(not r['opening']['score']['ok']for r in members.values())
        z[stage]=v
    require(len(tests)+4575<=50000,'allocation')
    return z,tests


if __name__=='__main__':
    r,tests=report()
    commit_once(path('supplement'),pack(r))
    commit_once(path('paired'),pack(tests))
    print({k:[v['grades'],v['failed']]for k,v in r.items()},len(tests))
