"""Third vocabulary, frozen after development. No easy raw-input cases
in the primary metric. Each draw shares a donor with three counterfactuals."""
import argparse
import numpy as np
import panels
from mixtures import materialize

OPS=(lambda a,b: np.sin(a+b*b/2),
     lambda a,b: np.tanh(a-2*b)*np.sin(3*b),
     lambda a,b: np.clip(a,-1,1)*np.clip(b,-1,1)**2,
     lambda a,b: np.abs(a+.5*b)-np.abs(b-.5*a),
     lambda a,b: np.log1p((a-b)**2),
     lambda a,b: np.exp(-a*a)*np.cos(b+1),
     lambda a,b: np.sin(a)*np.sin(a+b),
     lambda a,b: np.arctan(2*a*b-b))


def make():
    old=panels.NEW
    try:
        panels.NEW=OPS
        return materialize(937001,96,True,'peer')
    finally:
        panels.NEW=old


if __name__=='__main__':
    np.savez('third.npz',**make())
