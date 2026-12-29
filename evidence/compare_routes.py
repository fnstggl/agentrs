"""Compare learned and conventional graph selection, paired by donor."""
import argparse
import json
import time
import torch
import numpy as np
import routing as R
from summarize import paired


def load(path):
    d=np.load(path)
    return {k:torch.tensor(v) for k,v in d.items()}


def compare(tr,te):
    tic=time.process_time()
    m=R.learn(tr)
    report=R.assess(tr,te,m)
    report.update(training_cpu_s=time.process_time()-tic,practice_cpu_s=float(tr['cpu_s']),
                 evaluation_cpu_s=float(te['cpu_s']),seed=int(te['seed']),practice=int(tr['seed']),
                 kinds=R.KINDS,rows_per_recipient=[8,12,20,32])
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('practice')
    p.add_argument('challenge')
    a=p.parse_args()
    print(json.dumps(compare(load(a.practice),load(a.challenge)),allow_nan=False,separators=(',',':')))
