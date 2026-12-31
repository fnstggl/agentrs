"""A necessary rank test for any two frozen real features on finite designs."""
import itertools,json
import numpy as np
if __package__:
    from . import cells,slab
else:
    import cells,slab

UNIT=cells.MASS
ROWS=2048


def achievable(low,high,observed,tail):
    # A relaxation witness with two arbitrary real functions of a scored row
    # and two independently chosen slopes per hypothesis. No head training.
    m=observed.astype(float)
    p=low/low.sum()
    center=p@m
    res=m-center
    # Power iteration on the weighted covariance of centered alternative paths.
    top=res[0].copy()
    for _ in range(8):
        top=(p*(res@top))@res
        top/=max(.000001,np.linalg.norm(top))
    # Round the proposed real features and slopes, then count provable hits
    # using only exact integer predictions. The alternative mean can differ
    # by one unit on the 1/64 grid.
    u=np.rint(center).astype('i8')
    v=np.rint(top*65536).astype('i8')
    slope=np.rint(res@top).astype('i8')
    cells.check(abs(slope).max()<2**35 and abs(v).max()<=65536,'projection scale')
    delta=np.abs((observed-u)*65536-slope[:,None]*v)
    missed=(delta>(160*64-1)*65536).sum(1)
    # Unexamined posterior mass always counted as missed.
    upper_missing=tail
    return max(0,int(ROWSDEN-upper_missing*ROWS-high@missed))


ROWSDEN=UNIT*ROWS


def assess(g,k,x,y,fit):
    low,high,means,size,tail=cells.cell(g,k,x,y,fit)
    n=min(42,len(low))
    d=np.asarray([(np.abs(w-means[:n])>320*64+2).sum(1) for w in means[:n]])
    triples=np.array(list(itertools.combinations(range(n),3)))
    i,j,h=triples.T
    width=np.minimum.reduce([d[i,j],d[j,h],d[i,h]])
    full=width*low[h]
    conditional=full/np.maximum(1,high[i]+high[j]+high[h])
    cache={}
    def certify(ix):
        if ix not in cache:
            ids=triples[ix]
            key=means[ids]
            limit=min(int(width[ix]),48)
            forced,steps=slab.certificate(key,limit,3800,16)
            lo=int(low[ids].sum())
            hi=int(high[ids].sum())
            charge=forced*int(low[ids].min())
            cache[ix]=dict(ranks=ids.tolist(),forced=forced,branches=steps,
                packet_mass_floor=lo,packet_miss_floor=charge*UNIT//max(hi,1),all_miss_floor=charge)
        return cache[ix]
    selected=certify(int(np.argmax(conditional)))
    occupied=set()
    packed=[]
    for ix in np.argsort(-full,kind='stable'):
        if full[ix]==0 or len(packed)>=5:
            break
        if not occupied.intersection(triples[ix]):
            packed.append(certify(int(ix)))
            occupied.update(triples[ix])
    lower=max(selected['all_miss_floor'],sum(t['all_miss_floor'] for t in packed))
    feasible=achievable(low,high,means,tail)
    cells.check(0<=lower<=ROWSDEN-feasible,'combined bounds')
    return dict(g=g,k=k,options=size,top_mass_floor=UNIT-tail,lower_misses=lower,
                feasible_hits=feasible,conditional=selected,packing=packed)


def report(units):
    result={}
    for k in ('Window','Motion'):
        group=[row for row in units if row['k']==k]
        cells.check(len(group)==8,'groups')
        result[k]=dict(miss_floor=sum(row['lower_misses'] for row in group)/(8*UNIT),
                       quality_ceiling=1-sum(row['lower_misses'] for row in group)/(8*ROWSDEN),
                       conditional_quality_ceiling=1-sum(row['conditional']['packet_miss_floor']
                                                         for row in group)/(8*ROWSDEN),
                       relaxed_quality_example=sum(row['feasible_hits'] for row in group)/(8*ROWSDEN))
    return dict(unit=UNIT,rows=ROWS,summary=result,units=units)


if __name__=='__main__':
    print(json.dumps(report([assess(*v) for v in cells.rows()]),sort_keys=True,separators=(',',':')))
