"""Fit an evidence update on archived four-input experience alone."""
from allocate_live import *
from swm2.v3gpu import credit
from swm2.v3gpu.weave import catalogue, evaluate, E, CV


def stream(i):
    bank,axis=load(CACHE,ORIGIN_ALLOC,i)
    tasks=worlds(ORIGIN_ALLOC,i)[0]
    cat=catalogue(4,(4,))
    center=bank[0],E.move(bank[1],E.universal()[:1])
    delta,prior=F.edits(F.Explore(axis))
    ops=E.move(bank[1],delta)
    def emit(j):
        bits,u=divmod(j,len(cat[1]))
        return F.C.Program(cat[1][u],CV.signs(center,bits),.03)
    for x,y in tasks:
        # Nested support observations, plus an offer pool
        # disjoint from the 18 future outcomes that train the update.
        full=evaluate(bank,x[:12],E.universal(),cat)
        for n in (8,10,12):
            rank=A.fit(full[:,:,:n],y[:n],.03)[0].amin(0)
            programs=[emit(j) for j in rank.topk(32,largest=False).indices.tolist()]
            v=F.render(programs,x,ops)
            loss,a,b=A.fit(v[:,:n],y[:n],.03)
            feat=credit.features(v[:,:n],y[:n],a,b,a*v[:,12:30]+b,loss)
            yield feat,prior.log().repeat(32),a*v[:,30:]+b-y[30:]


def train():
    t=time.process_time()
    records=[rec for i in range(16) for rec in stream(i)]
    assert len(records)==16*8*3
    before=time.process_time()
    policy,trace=credit.learn(records)
    return dict(source=ORIGIN_ALLOC,tasks=128,contexts=len(records),fits=384*(26880+4000),
                cpu_setup=before-t,cpu_train=time.process_time()-before,
                weights=policy.weights,trace=trace)


if __name__=='__main__':
    print(json.dumps(train(),indent=1,allow_nan=False))
