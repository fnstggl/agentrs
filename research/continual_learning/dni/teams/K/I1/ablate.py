"""Team K critic: two cheap resolving runs on I1's toy, using I1's code read-only (imported, never modified).

Arms (all on I1's exact worlds/streams/probes; I1's run() is deterministic per seed):
  cacheonly  : libra_c with the MDL abstraction step disabled (compress() is a no-op), i.e. a reuse-weighted
               episodic program cache over the 16 primitives. Isolates what the MDL abstraction adds.
  rawmem_eq / rawmem_inf with --m_ret 1 : oracle raw memory retrieving 1 (not 2) most recent past task per
               component concept, to test whether I1's m_ret=2 setting starved the equal-compute baseline.

Run (one seed per invocation, < 2 min, CPU 103 only):
  OMP_NUM_THREADS=1 taskset -c 103 /workspace/venvs/clr/bin/python ablate.py --seed 0 --p_noise 0.5
Output: results/curriculum_p{p}_s{seed}_B50000.json (I1's result schema) in this folder.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', 'I1'))
import toy_libra as T  # noqa: E402

_Orig = T.Learner


class CacheOnly(_Orig):
    def compress(self):  # no MDL abstraction: only the reuse-weighted cache remains
        return


def factory(method, **kw):
    if method == 'cacheonly':
        return CacheOnly('libra_c', **kw)
    return _Orig(method, **kw)


T.Learner = factory

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--p_noise', type=float, default=0.5)
    ap.add_argument('--methods', nargs='+', default=['cacheonly', 'rawmem_eq', 'rawmem_inf'])
    ap.add_argument('--m_ret', type=int, default=1)
    a = ap.parse_args()
    r = T.run(a.seed, 'curriculum', 50000, a.methods, os.path.join(HERE, 'results'), a.m_ret, a.p_noise)
    print(T.summarize(r), flush=True)
