"""Optional disjoint engineering checks of the two reservation baselines."""
import json
if __package__:
    from . import atlas,test_rival
else:
    import atlas,test_rival


def run():
    out=[]
    original=test_rival.rival
    try:
        for method,engine,labels,count in (('rival',original,('single','reserve','fill'),3),
                                           ('atlas',atlas,('fill',),14)):
            test_rival.rival=engine
            for seed in range(count):
                for law in labels:
                    results,x,y=test_rival.exercise(seed,law)
                    stages={}
                    for n,v in zip((16,32),results):
                        stages[str(n)]=dict(zip(('buy_cpu','fit_cpu','kind','deficit','retained_exact',
                                                 'prefix_errors','accuracy','first_accuracy'),v))
                    out.append(dict(solver=method,seed=920000009+seed,law=law,stages=stages))
    finally:
        test_rival.rival=original
    return out


if __name__=='__main__':
    print(json.dumps(run(),sort_keys=True,separators=(',',':')))
