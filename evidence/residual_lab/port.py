"""A single public entry point for deterministic binary final-answer streams.
Do not send a known contradiction for deployment. Explicit refusal if the
unused search budget cannot produce even a consistent repair.
"""
from .distinguish import Learner,short_first,Program,digest,check
from .complete import solve

def investigate(ask,cap,initial=(),max_states=6,search_limit=1000000):
    live=Learner(2,cap,ask,initial)
    stop=live.run(short_first())
    valid=live.valid()
    chosen=live.graph if valid else None
    bill={}
    if not valid:
        chosen,bill=solve(list(live.data.items()),maximum=max_states,cap=search_limit)
    if chosen:
        program=Program.load(chosen)
        check(all(program.run(list(w))[-1]==v for w,v in live.data.items()))
    return dict(raw=chosen,sha=digest(chosen) if chosen else None,
                reason='witnesses' if valid else 'pool' if chosen else 'abstain',
                stop=stop,paid=list(live.data.items()),events=live.attempts,
                witnesses=live.changes,rejected=None if valid or not live.graph else digest(live.graph),
                reconstruction=bill)
