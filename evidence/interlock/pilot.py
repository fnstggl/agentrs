"""Pretraining development screen, including merge failures and class-restricted ambiguity."""
from time import process_time
from pathlib import Path
import json
import numpy as np
from .host import Device, KINDS, offers
from lab.interlock import simulate, scores, refit, all_programs, compile_vm, Program, check


def measure(device, policy):
    tick = process_time()
    programs = all_programs()
    words,answers = map(list,zip(*device.initial()))
    pred = simulate(programs,words)
    active = np.arange(len(programs))
    checks = len(programs)*8
    trace = []
    out = dict(case=device.kind,group=device.group,side=device.side,policy=policy,trace=trace)
    for j in range(25):
        loss,heads = scores(pred,answers)
        exact = np.flatnonzero(loss==0)
        check(len(exact)>0)
        if j in (0,8,24):
            if j==8:
                selected=programs[exact[0]]
            def grade(t):
                p = Program.load(compile_vm(t))
                h = refit(np.asarray([p.run(w)[-1] for w in words]),np.asarray(answers))
                return sum(h[p.run(w)[-1]]==device.answer(w) for w in device.test())
            out[str(8+j)] = dict(pool=len(exact),fresh=grade(programs[exact[0]]),
                    fixed=grade(selected) if j else None,start=grade(programs[0]),
                    reference=grade(device.reference() if device.kind in KINDS[:2] else programs[0]))
        if j==24:
            break
        options=offers(device.group,j)
        pred_next=simulate(programs[exact],options)
        forecasts=np.take_along_axis(heads[exact],pred_next,axis=1)
        prob=forecasts.mean(0)
        ix=int(np.minimum(prob,1-prob).argmax()) if policy=='adaptive' else 0
        word=options[ix]
        checks+=len(exact)*32+len(programs)
        y=device.answer(word)
        trace.append([ix,float(prob[ix]),y])
        words.append(word)
        answers.append(y)
        pred=np.column_stack([pred,simulate(programs,[word])])
    out.update(cpu=process_time()-tick,candidate_words=checks,cost=320)
    return out


if __name__=='__main__':
    for g in range(2):
        for k in KINDS:
            for b in range(2):
                for p in ('blind','adaptive'):
                    print(json.dumps(measure(Device(g,k,b),p)),flush=True)
