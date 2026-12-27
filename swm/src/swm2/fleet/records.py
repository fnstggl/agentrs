"""Records of the batched engine. Private and large things stay under /workspace; compact results are copied to results/swm3/fleet by hand after a look."""
import hashlib
import json
import os
import secrets

import torch

RUNS = os.environ.get("FLEET_RUNS", os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "results", "swm3", "fleet", "runs")))


def source():
    """Digest of the code that can influence a number: this package and the parts of ``investigation`` it uses."""
    here = os.path.dirname(os.path.abspath(__file__))
    old = os.path.join(here, "..", "investigation")
    fs = [os.path.join(here, f) for f in sorted(os.listdir(here)) if f.endswith(".py")] + [os.path.join(old, f) for f in ("episodes.py", "rule.py", "sources.py")]
    return hashlib.sha256(b"".join(open(f, "rb").read() for f in fs)).hexdigest()[:16]


SOURCE = source()
PROCESS = secrets.token_hex(4)                                                              # names this process: several records of one process share one counter of updates


BEFORE = {}                                                                                   # name of a record -> counters of other processes whose version of it this process replaces


def before(name, p):
    """{process: its highest counter}: what a replaced record knew, so that no interruption makes work disappear (R000014/F43)."""
    if name not in BEFORE:
        old = json.load(open(p)) if os.path.exists(p) else {}
        a = dict(old.get("replaced", {}))
        if old.get("process") not in (None, PROCESS):
            a[old["process"]] = max(a.get(old["process"], 0), old["process_updates"])
        if old.get("updates_before_interruption"):
            a[f"before {old['process']}"] = old["updates_before_interruption"]
        BEFORE[name] = a
    return BEFORE[name]


def save(name, obj):
    os.makedirs(RUNS, exist_ok=True)
    p = os.path.join(RUNS, name + ".json")
    from . import engine as F
    json.dump(dict(obj, process=PROCESS, process_updates=F.MADE[0], replaced=before(name, p), made_by=SOURCE, device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", torch=torch.__version__), open(p + ".tmp", "w"))
    os.replace(p + ".tmp", p)


def keep(name, obj):
    """Tensors and everything needed to continue exactly."""
    os.makedirs(RUNS, exist_ok=True)
    p = os.path.join(RUNS, name + ".pt")
    torch.save(obj, p + ".tmp")
    os.replace(p + ".tmp", p)


def load(name):
    p = os.path.join(RUNS, name)
    return torch.load(p + ".pt", map_location="cpu", weights_only=True) if os.path.exists(p + ".pt") else json.load(open(p + ".json"))
