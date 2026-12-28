"""The only entrance to experiments under the contract v3 on the CPU branch.

  launch.py calibrate [relate]                 price list of all operations (once, then frozen); of the later ones
  launch.py plan NAME                          writes PLAN files of a campaign (before anything of it is computed)
  launch.py run NAME [JOB ...]                 computes the jobs of a planned campaign that are not finished
  launch.py show                               campaigns, finished and open jobs

Every call checks the owner's contract first (``pins.preflight``). The receipt goes into the header of every record; the reader refuses records without one."""
import hashlib
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "..", "..", "src"), HERE]

from swm2.v3cpu import pins                                                                  # noqa: E402

OUT = os.environ.get("AGENTRS_V3_OUT", os.path.abspath(os.path.join(HERE, "..", "..", "..", "results", "swm3", "v3cpu")))


def path(*a):
    p = os.path.join(OUT, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def text(x):
    return json.dumps(x, sort_keys=True)


def write(name, job, rows, receipt, started, plan):
    """Rows first, then a header that names their digest: a run without header did not finish"""
    f = path("runs", name, job + ".jsonl")
    body = "".join(text(r) + "\n" for r in rows)
    open(f, "w").write(body)
    head = {"campaign": name, "job": job, "receipt": receipt, "plan": plan, "rows": len(rows), "rows_sha256": hashlib.sha256(body.encode()).hexdigest(), "cpu_s": round(time.process_time() - started[0], 1),
            "wall_s": round(time.time() - started[1], 1), "at": time.strftime("%Y-%m-%d %H:%M", time.gmtime())}
    open(f[:-1 - len("jsonl")] + ".head.json", "w").write(text(head))


def dispatch(name, only, receipt):
    import campaigns as C
    p = path("plans", name + ".json")
    if not os.path.exists(p):
        raise SystemExit(f"{name}: no plan. A campaign is planned before it is computed (launch.py plan {name})")
    raw = open(p, "rb").read()
    plan, digest = json.loads(raw), hashlib.sha256(raw).hexdigest()
    for job in plan["jobs"]:
        head = path("runs", name, job + ".head.json")
        if (only and job not in only) or os.path.exists(head):
            continue
        lock = head + ".lock"
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        try:
            t = time.process_time(), time.time()
            print("---", time.strftime("%H:%M:%S", time.gmtime()), name, job, flush=True)
            rows = C.CAMPAIGNS[plan["campaign"]].job(plan, job)
            write(name, job, rows, receipt, t, digest)
            print("finished", name, job, len(rows), "rows", round(time.time() - t[1]), "s", flush=True)
        finally:
            os.remove(lock)


def main(argv):
    receipt = pins.preflight()
    torch.set_num_threads(1)
    print("contract checked", receipt["seal"], flush=True)
    import campaigns as C
    if argv[0] == "calibrate":
        C.calibrate(path("WORK.json")) if len(argv) == 1 else C.calibrate_relate(path("WORK_RELATE.json"))
    elif argv[0] == "plan":
        p = path("plans", argv[1] + ".json")
        if os.path.exists(p):
            raise SystemExit("this plan exists and is not replaced")
        plan = dict(C.CAMPAIGNS[C.kind_of(argv[1])].plan(argv[1]), campaign=C.kind_of(argv[1]), name=argv[1], written=time.strftime("%Y-%m-%d %H:%M", time.gmtime()), contract=receipt["rev"], code=receipt["code"])
        open(p, "w").write(json.dumps(plan, indent=1, sort_keys=True) + "\n")
        print("planned", argv[1], len(plan["jobs"]), "jobs")
    elif argv[0] == "run":
        dispatch(argv[1], set(argv[2:]), receipt)
    elif argv[0] == "show":
        for f in sorted(os.listdir(path("plans", ""))):
            plan = json.load(open(path("plans", f)))
            open_ = [j for j in plan["jobs"] if not os.path.exists(path("runs", plan["name"], j + ".head.json"))]
            print(plan["name"], plan["written"], f"{len(plan['jobs']) - len(open_)} of {len(plan['jobs'])} finished", "open:", " ".join(open_[:12]))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:] or ["show"])
