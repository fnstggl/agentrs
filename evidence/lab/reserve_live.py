"""D08 mechanical witness. Freeze before purchase and fit only the new labels table."""
import json
from copy import deepcopy
from .agent import prepare,port,encode
from .policy import investigate,STOP
from .reserve import freeze
from .refit import refit
from .export import compile_table
from .graph import check


def step(base,past,offers,est,ask,m,emit,cap,cut=False,fee=10):
    options,forecasts,rejected,_=prepare(base,past,offers,m)
    fixed=freeze(options,m,cap)
    if fixed is None:
        emit(dict(declined=True,cap=cap,rejected=rejected,candidates=options))
        return None
    v=port(offers,fee)
    signal=[tuple(g[0] for _ in g) for g in forecasts] if cut else forecasts
    logits=investigate(est,signal,v,encode)
    action=max(logits,key=lambda x:(logits[x],x==STOP))
    w=None if action==STOP else offers[action[1][0]]
    emit(deepcopy(dict(frozen=fixed,candidates=options,forecasts=forecasts,
                       rejected=rejected,selected=w,logits=list(logits.values()))))
    data=list(past)
    if w is not None:
        data.append((w,tuple(ask(w))))
        m.add('deployment',steps=1,fees=fee,readings=1)
    model=refit(fixed,data,m)
    check(model['graph']==json.loads(fixed))
    return compile_table(**model).dump()
