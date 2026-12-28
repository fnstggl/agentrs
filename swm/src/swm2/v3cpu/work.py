"""Charges in whole units. One unit is one microsecond of one CPU core, taken from a table measured once per operation and size (``launch.py calibrate``) and then frozen: every replay is charged the
same, and learned and conventional learners are charged in the same currency. Measured time of a run is reported apart from it."""
import json
import os

PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "v3cpu", "WORK.json"))


class Table:
    def __init__(self, t=None):
        self.t = t if t is not None else json.load(open(PATH))

    def of(self, op, n=0, times=1):
        """Charge of ``times`` operations on ``n`` rows, linear between the measured sizes"""
        g = sorted((int(k), v) for k, v in self.t[op].items())
        if n <= g[0][0]:
            c = g[0][1]
        else:
            for (a, x), (b, y) in zip(g, g[1:]):
                if n <= b:
                    c = x + (y - x) * (n - a) / (b - a)
                    break
            else:
                c = g[-1][1] * n / g[-1][0]
        return max(1, int(round(c * times)))
