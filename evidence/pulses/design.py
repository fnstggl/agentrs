"""Pulse menus, independent of instrument keys and hidden goals."""
from random import Random
from .interface import opening


def reversals():
    return [[0,16]*5,[0]+[48]*9]


def double(a,b):
    return [t for i in (a,b,a,b,a) for t in (i,i+32)]


def fixed(b):
    rng = Random(626773)
    if b=='passive':
        return opening()+[[rng.randrange(64) for _ in range(10)] for _ in range(30)]
    if b=='coverage':
        return (opening()+reversals()+[double(0,i) for i in range(1,16)]
                +[double(0,i+16) for i in range(1,14)])
    raise ValueError('fixed')
