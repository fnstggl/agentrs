"""Separate readout for two validity challenges. Recheck original endpoints."""
from .records import (read,RULES,FIRST,units,canonical,digest,total,require,eligible,
                      path,commit_once,pack)
from .results import primary,mean,compare,FAMILY
from .supplement import collect


def inspect():
    scores,contrasts=primary()
    require(pack(scores)==path('scores').read_bytes() and pack(contrasts)==path('contrasts').read_bytes(),
            'old grades')
    s=collect()
    require(pack(s)==path('supplement').read_bytes(),'earlier controls')
    q,pairs=primary(designs=('distinct','rival'))
    old,new=read('buy-rival'),read('buy-distinct')
    actions={}
    for g,k in units():
        a,b=old[g,k],new[g,k]
        differing=[j for j in range(32)if a['x'][j]!=b['x'][j]]
        j=differing[0]if differing else 32
        require(a['y'][:j]==b['y'][:j],'common observations')
        actions[str(g)+'/'+k]=dict(indices=differing,removed=b['work'].get('replicas',0))
    rows=read('plausible',FIRST+4000)
    values={}
    bills={}
    failed=0
    for (g,k),v in rows.items():
        for m in ('buy','head','fit','strip'):
            bills.setdefault('source/'+m,[]).append(v['source'][m])
        bills.setdefault('buy',[]).append(v['tape']['cost'])
        for name,z in v['arms'].items():
            a=z['score']
            require(a['artifact']==z['body']['sha']==digest(z['body']['raw'].encode())
                    and a['prefix']==v['tape']['sha'],'deployment')
            if z['message']:
                require(bytes.fromhex(z['message'])[0]in (0,255),'anchor')
            c=total(z['charge'],a['fee'])
            bills.setdefault(name,[]).append(c)
            require(a['ok']==(v['tape']['ok'] and eligible(c))
                    and a['q']==(a['hits']/5888 if a['ok']else 0.),'grade')
            values.setdefault(k+'/'+name,[]).append(a['q'])
            failed+=int(not a['ok'])
    for k in RULES:
        for m in ('intact','guard','guard-misleading','wrong','misleading','deleted'):
            pairs[k+'/receiver/'+m]=compare(values[k+'/'+m],values[k+'/absent'])
        for m in ('wrong','restored','misleading','guard'):
            pairs[k+'/intact/'+m]=compare(values[k+'/intact'],values[k+'/'+m])
    require(len(pairs)+len(contrasts)+len(s['comparisons'])<FAMILY,'allocation')
    return dict(actions=actions,primary=q,comparisons=pairs,receiver=values,
                means={k:mean(v)for k,v in values.items()},failed=failed,
                cost={k:total(*v)for k,v in bills.items()})


if __name__=='__main__':
    z=inspect()
    commit_once(path('challenges'),pack(z))
    print(z['failed'],z['primary']['failed'],len(z['comparisons']))
