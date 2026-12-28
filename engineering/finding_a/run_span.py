"""Run independent streams in parallel, one BLAS thread per process."""
import json
from pathlib import Path
import time
from concurrent.futures import ProcessPoolExecutor
import sys

import representation as rep

def worker(seed):
    start = time.process_time()
    data = rep.report(902608, seed, 64)
    data.update(cpu=time.process_time()-start, seed=seed)
    return data

if __name__ == '__main__':
    with ProcessPoolExecutor(4) as pool:
        records = list(pool.map(worker, range(16)))
    out = dict(namespace=902608, cases_per_family_per_seed=64, counts=rep.COUNTS,
               labels_per_task=32, budgets=rep.N, streams=records)
    with Path(sys.argv[1]).open('x') as fd:
        json.dump(out,fd,allow_nan=False)
