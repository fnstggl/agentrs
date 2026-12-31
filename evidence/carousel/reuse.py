"""Send only a contact operator and its open relative slots, without a response table."""
import sys
from .records import require,total,read,archive,measure,digest,canonical
from . import challenge,grade,host,edits


def strip(donor):
    require(edits.lower(donor['spec'])['raw']==donor['raw'],'donor assembly')
    links=donor['spec'][0]
    return bytes([len(links),*links])


def rotate(wire):
    lookup={tuple(t):j for j,t in enumerate(edits.EDGE.tolist())}
    out=[]
    for z in wire[1:]:
        kind,i,j=edits.EDGE[z].tolist()
        out.append(lookup[(kind,*sorted([(i+1)%6,(j+1)%6]))])
    return bytes([len(out),*sorted(out)])


def rebind(wire,rows):
    require(wire[0]==len(wire)-1,'wire size')
    return edits.lower([list(wire[1:]),rows])


def unit(t,d,u):
    goals=host.goals(t['installation'],t['k'])
    a,b=measure(strip,d)
    g,h=measure(strip,u)
    wrong,fee=measure(rotate,a)
    (s,w),cost=measure(challenge.infer,t['x'],t['y'])
    rows=w['medoid'][1]
    outcome={}
    for m,wire in dict(intact=a,deleted=bytes([0]),absent=bytes([0]),
                       wrong=wrong,restore=a,misleading=g).items():
        raw,price=measure(rebind,wire,rows)
        v=dict(raw,cost=total(cost,price))
        result=grade.one(t,v,16,goals)
        outcome[m]=dict(wire=wire.hex(),spec=v['spec'],cost=v['cost'],bind=price,result=result)
    for i,j in [('intact','restore'),('absent','deleted')]:
        require(all(outcome[i]['result'][k]==outcome[j]['result'][k]
                    for k in ('artifact','prediction','head')),'restoration')
    return dict(g=t['g'],k=t['k'],installation=t['installation'],sha=t['sha'],
                original=d['sha'],other=u['sha'],strip=b,other_strip=h,rewire=fee,fit=cost,
                work=w,project=s,outcome=outcome)


if __name__=='__main__':
    donors=read('revised-rival')
    tapes=read('buy-reuse')
    def release(g,k):
        def giver(rule):
            return donors[g,rule]['arms']['learned']
        return unit(tapes[g,k],giver(k),giver('Dwell' if k=='Yield' else 'Yield'))
    archive('reuse',release)
