"""Opaque software settings. Host-only calls to the standard library.
Synthetic integration tasks, actual option resolution. No user files or process environment.
"""
from configparser import ConfigParser
from random import Random
import argparse


def setup(h,j):
    rng=Random(f'flags/{h}/{j}')
    left=rng.sample(range(6),3)
    initial=rng.sample(range(64),8)
    return left,[v*65 for v in initial]


def job(h,j,kind):
    roles,_=setup(h,j)
    a,b,c=roles
    if kind in ('keep','invert'):
        return lambda x: ((x>>a)&1)^int(kind=='invert')
    if kind=='source':
        return lambda x: (x>>a)&1
    if kind not in ('config','command','both'):
        raise ValueError(kind)
    rng=Random(f'layered/{h}/{j}')
    # Both setting engines have the same answers when commissioning ties
    # value channels together. Their physical inputs and effects diverge later.
    gate=rng.choice([k for k in range(6) if k not in roles])
    if kind=='command':
        a+=6
        b+=6
        c+=6
    parser=argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--on',action='store_true',dest='flag')
    parser.add_argument('--off',action='store_false',dest='flag')
    def call(x):
        bit=lambda k: (x>>k)&1
        if kind in ('both','config'):
            ini=ConfigParser(interpolation=None)
            ini['DEFAULT']={'log':str(bit(a))}
            ini['job']={'log':str(bit(c))} if bit(b) else {}
            value=ini.getboolean('job','log')
            if kind=='config':
                return int(value)
            cli=['--on' if bit(c+6) else '--off'] if bit(gate+6) else []
        else:
            value=bool(bit(a))
            cli=['--on' if bit(c) else '--off'] if bit(b) else []
        return int(parser.parse_args(cli,namespace=argparse.Namespace(flag=value)).flag)
    return call


def reference(h,j,kind,x):
    a,b,c=roles=setup(h,j)[0]
    bit=lambda k: (x>>k)&1
    if kind in ('keep','source','invert'):
        return bit(a)^int(kind=='invert')
    if kind=='command':
        return bit(c+6) if bit(b+6) else bit(a+6)
    gate=Random(f'layered/{h}/{j}').choice([k for k in range(6) if k not in roles])
    if kind=='both' and bit(gate+6):
        return bit(c+6)
    return bit(c) if bit(b) else bit(a)
