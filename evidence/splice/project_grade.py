"""Refit the selected projection graphs in isolation from their selection."""
from pathlib import Path
import json
from lab.graph import check
from work.route import canonical,digest
from .obscured import draw,artifact,refit,LAWS

ROOT=Path(__file__).parent


def grade(case):
    law,i=case['law'],case['index']
    host,rows,qs=draw('test-pair',law,i)
    y=[host.ask(q) for q in qs]
    def hit(raw,data):
        return sum(a==b for a,b in zip(refit(raw,data,qs),y,strict=True))
    out=[]
    for j,n in enumerate([16,32]):
        part={}
        for key,v in case['results'][j]['picks'].items():
            if v is None:
                part[key]=None
                continue
            code,h,w=v
            check(type(h) is int and 0<=h<=w)
            raw=artifact([int(x,16) for x in code])
            check(refit(raw,rows[:n],[w for w,b in rows[:n]])==[b for w,b in rows[:n]])
            part[key]=[hit(raw,rows[:n]),hit(raw,rows),digest(raw.encode())]
        out.append(part)
    return dict(law=law,index=i,grades=out)


def summary(data):
    for law in (*LAWS,'total'):
        sub=[x['grades'] for x in data if law in (x['law'],'total')]
        print(law,len(sub))
        for k in sub[0][0]:
            print(k,*[[sum(x[j][k][d] for x in sub if x[j][k] is not None),
                            sum(x[j][k] is None for x in sub)]
                         for j,d in ((0,0),(0,1),(1,0))])


if __name__=='__main__':
    cases=json.loads((ROOT/'projected.json').read_bytes())
    check([(x['law'],x['index']) for x in cases]==[(k,i) for k in LAWS for i in range(32)])
    print(canonical([grade(x) for x in cases]).decode())
