"""Respond to successive deadlines using only the prefix available at that request."""
import marshal,sys
import numpy as np
from lab.traverse import execute,fit
from .grade import grade_one
from .links import simple
from .port import history,prices
from .grammar import ranking
from .reason import prepare,encode,combine,load_net
from .records import FIRST,archive,read,require,canonical,digest,eligible,measure
from .memo import update,forecast,store
from .rebind import LIFT

METHODS=('retained','erased','cache','fresh','incremental')
DEADLINES={'repeat':(4,8,16,32),'final':(32,)}


def respond(method,prior,blob,group,x,y):
    history(x,y,len(x))
    log=dict(prefix=digest(canonical([x,y])),prices=prices(len(x)),loaded=False)
    state=marshal.loads(blob) if blob else None
    spec=simple(x,y)
    if not spec:
        if prior is None:
            prior=load_net(group,'live',10000)
            log['loaded']=True
        net,log['prior']=prior
        if method=='incremental':
            state,data,tested=update(state,x,y)
        else:
            _,data=prepare(x,y)
            tested=25
        options,_,frames,inv=data
        z,state=forecast(net,frames,method,state,log)
        score,fields=ranking(frames,z)
        i=int(score[inv].argmin())
        spec=dict(kind='program',code=options[i][0]['code'],field=fields[inv[i]].astype(int).tolist())
        log.update(tested=tested,eligible=len(options),index=i,logits=digest(z.tobytes()))
    v=encode(spec)
    raw=v['raw']
    sign=fit(execute(raw,x),y)
    message=canonical([raw,sign])
    blob=store(state)
    log.update(bytes=len(blob),stored=digest(blob),sent=len(message),reply=digest(message),
               raw=raw.replace(LIFT,'@move@'),artifact=v['sha'],head=sign)
    return prior,blob,log


def serve(t,group,mode,method):
    blob=b''
    prior=None
    records={}
    fees=[]
    for n in DEADLINES[mode]:
        x,y=t['x'][:n],t['y'][:n]
        (prior,blob,row),fee=measure(respond,method,prior,blob,group,x,y)
        fees.append(fee)
        bill=combine(fees)
        records[str(n)]=dict(row,cost=fee,total=bill,ok=eligible(bill) and eligible(t['cost'],10))
        if not eligible(bill):
            break
    return records


def unit(t):
    g,k=t['g'],t['k']
    h=g-FIRST
    methods=list(METHODS)
    i=h%len(methods)
    order=methods[i:]+methods[:i]
    arms={}
    for mode in list(DEADLINES)[::1-2*(h%2)]:
        arms[mode]={m:serve(t,h,mode,m) for m in order}
    return dict(g=g,k=k,sha=t['sha'],order=order,arms=arms)


def evaluate(t,goals,bundle,old):
    x,y=t['x'],t['y']
    require(digest(canonical([x,y]))==bundle['sha']==old['sha']==t['sha'],'join')
    control=bundle['arms']['repeat']['fresh']
    goal=np.asarray(goals['y'])
    result={}
    for mode,streams in bundle['arms'].items():
        result[mode]={}
        for method,v in streams.items():
            out={}
            for n in DEADLINES[mode]:
                p=str(n)
                row=v.get(p)
                if row is None:
                    require(v and not v[list(map(str,sorted(map(int,v))))[-1]]['ok'],'absent')
                    out[p]=dict(ok=False,q=0,hits=0,exact=False)
                    continue
                raw=row['raw'].replace('@move@',LIFT)
                require(digest(raw.encode())==row['artifact'] and row['prefix']==digest(canonical(
                    [x[:n],y[:n]])) and row['prices']==prices(n),'commitment')
                z=execute(raw,goals['x'])
                a=grade_one(execute(raw,x[:n]),z,y[:n],goal,row['ok'])
                require(row['head']==a['head'] and not a['paid_wrong'],'fit')
                reference=control.get(p,{}).get('artifact')
                if n in (16,32):
                    reference=old['arms']['live' if n==16 else 'live-cold']['sha']
                out[p]=dict(a,exact=row['artifact']==reference,
                    same_logits=row.get('logits')==control.get(p,{}).get('logits'))
            result[mode][method]=out
    return result


def grade(t,goals,bundle,old):
    out,c=measure(evaluate,t,goals,bundle,old)
    return dict(g=t['g'],k=t['k'],sha=t['sha'],scores=out,cost=c)


if __name__=='__main__':
    for b in sys.argv[2:]:
        tapes=read('tapes-'+b)
        if sys.argv[1]=='fit':
            archive('service-'+b,lambda g,k:unit(tapes[g,k]))
        else:
            require(sys.argv[1]=='grade','mode')
            fits,goals,old=read('service-'+b),read('goals'),read('learn-'+b)
            archive('service-grade-'+b,lambda g,k:grade(tapes[g,k],goals[g,k],fits[g,k],old[g,k]))
