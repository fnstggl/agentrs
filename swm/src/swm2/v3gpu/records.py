"""Records of v3 runs under /workspace (private and large things); experiments/swm3/v3/report.py reads them and writes the compact public form."""
import hashlib
import json
import os
import sys
import time

import torch

from swm2.fleet.records import RUNS, keep, load                                               # noqa: F401  the same places as the other runs
from swm2.fleet.records import source as _old                                                # noqa: F401

HERE = os.path.dirname(os.path.abspath(__file__))


def source():
    return hashlib.sha256(b"".join(open(os.path.join(HERE, f), "rb").read() for f in sorted(os.listdir(HERE)) if f.endswith(".py"))).hexdigest()[:16]


SOURCE, T0 = source(), time.time()


def save(name, obj):
    """Every record names the code, the arguments, the hours and the device it was made with."""
    p = os.path.join(RUNS, name + ".json")
    d = dict(obj, arguments=sys.argv[1:], made_by=SOURCE, hours=round((time.time() - T0) / 3600, 4), device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    with open(p + ".tmp", "w") as f:
        json.dump(d, f)
    os.replace(p + ".tmp", p)


def facts(name):
    """The record of a run (numbers, arguments). ``load`` prefers the weights or tables that may be kept under the same name"""
    with open(os.path.join(RUNS, name + ".json")) as f:
        return json.load(f)


def cap(gb=None):
    """This process may take no more than its share of the card (what the queue gave it, or ``gb``): other experiments run beside it."""
    gb = float(os.environ.get("FLEET_GB", gb or 3)) - 0.6
    torch.cuda.set_per_process_memory_fraction(gb * 2 ** 30 / torch.cuda.get_device_properties(0).total_memory)
    return gb
