"""Local interface for scripted parity checks. No recruitment, network or data logging."""
from .schema import load,dump,View,require
from .port import PRESS,SAMPLE,RESET,FINISH
from .deploy import Challenge
from .run import evaluate

TUTORIAL=("Each row shows a channel over eight earlier observations and the current time. "
          "The last column shows ? for an unmeasured lamp. Buttons may change several "
          "settings. Sampling reads lamps. Reset restores the start. Finish ends investigation. "
          "Prices subtract thousandths of one point. Maximize the fraction of fresh settings "
          "where the requested lamp reaches the target after your final toggle, minus costs. "
          "At the end submit one toggle bit per setting in order 0 through 63. "
          "Channel 0 is the low bit. There is no clock deadline in this development version.")


def render(v):
    lines=[f"lamp {v.goal.handle} target {v.goal.target} moves {v.remaining}"]
    for key,row in v.items:
        label=('setting','lamp')[row[0]]
        lines.append(f"{label} {key} "+' '.join('?' if x==-1 else str(x) for x in row[1:]))
    for i,((op,args),price) in enumerate(zip(v.legal,v.prices)):
        name={PRESS:'press',SAMPLE:'sample',RESET:'reset',FINISH:'finish'}[op]
        lines.append(f"{i} {name} {' '.join(map(str,args))} cost {price}")
    return '\n'.join(lines)


def play(host,read=input,show=print):
    show(TUTORIAL)
    log,views=[],[]
    raw=dump(host.reset())
    cost=0
    while True:
        v=load(raw,View)
        screen=render(v)
        show(screen)
        if not v.legal:
            break
        log.append(screen)
        views.append(raw)
        idx=int(read('choice > '))
        require(0<=idx<len(v.legal))
        nxt,paid=host.step(v.legal[idx])
        cost+=paid
        raw=dump(nxt)
    row=read('64 toggle bits > ').strip()
    require(set(row)<={'0','1'} and len(row)==64)
    data=list(map(int,row))
    host.commit(data)
    grade=host.cases()
    return dict(log=log,views=views,final=raw,cost=cost,table=data,grading=grade,
                quality=evaluate(data,grade)[0])


if __name__=='__main__':
    from .worlds.pairs import twins
    from .oracle import support
    ws=twins(172)
    data=play(Challenge(ws[0],support(ws)))
    print(data['quality']-data['cost']/1000)
