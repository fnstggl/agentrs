"""Several experiments one after the other in one process, so that the compiled training step is built once and not for each of them (2-4 minutes). Every experiment keeps its own
log and its own randomness (all streams are named); one that fails does not stop the next. The process ends badly if any of them failed.
python together.py "NAME: script.py args" "NAME: script.py args" .."""
import contextlib
import functools
import gc
import os
import runpy
import sys
import time
import traceback

if __name__ == "__main__":
    jobs, runs, bad = [a.split(":", 1) for a in sys.argv[1:]], os.environ["FLEET_RUNS"], []
    here = os.path.dirname(os.path.abspath(__file__))
    from swm2.fleet import banks, pool as PO                                                 # banks first: its class is built on the plain Pool
    assert banks.Bank
    PO.Pool = functools.lru_cache(None)(PO.Pool)                                             # read only, so one copy on the device serves all experiments
    for name, cmd in jobs:
        t, argv = time.time(), cmd.split()
        with open(f"{runs}/log_{name.strip()}.txt", "w", buffering=1) as f, contextlib.redirect_stdout(f), contextlib.redirect_stderr(f):
            sys.argv = argv
            try:
                runpy.run_path(os.path.join(here, argv[0]), run_name="__main__")
                ok = True
            except BaseException:
                traceback.print_exc()
                ok = False
                bad.append(name)
        import torch
        gc.collect()
        torch.cuda.empty_cache()
        print(time.strftime("%H:%M:%S"), name, "ended well" if ok else "FAILED", round(time.time() - t), "s", flush=True)
    sys.exit(1 if bad else 0)
