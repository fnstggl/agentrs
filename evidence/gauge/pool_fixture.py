"""Single-process smoke costs on constructed examples, never evaluation records."""
import json
import resource
from time import process_time

if __package__:
    from .test_pool import fixture
    from .pool import solve
else:
    from test_pool import fixture
    from pool import solve


def main():
    samples = []
    for i in range(5):
        x,y = fixture(32,i,True)
        for n in (16,32):
            t = process_time()
            a = solve(x[:n],y[:n])
            samples.append(dict(sector=i, n=n, cpu=process_time()-t, best=a['best'],
                                modal=a['modal'], marginal=a['marginal'],
                                peak_probability=a['map_probability']))
    print(json.dumps(dict(synthetic=samples, peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                     separators=(',',':'), sort_keys=True))


if __name__=='__main__':
    main()
