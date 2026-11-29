"""XA wrapper: ``python -m cam_live.eval.workshop`` with one addition - after the shared GPU lock is acquired, wait
(up to XA_MEM_WAIT_S, default 240 s) until XA_MIN_FREE_GB (default 22) of GPU memory is free, as eu_embed.py does:
the tenant that just released the lock moves its model to host memory only ~120 s later (AU offload), so loading
Ornith at once can run out of memory. Nothing else of the runner changes.

    python xa_lease_wait.py run --arm ... (eval.workshop's arguments)
"""
import os
import sys
import time


def main():
    import torch
    from cam_live.runtime import gpu_cycle
    need = float(os.environ.get("XA_MIN_FREE_GB", "22"))
    limit = float(os.environ.get("XA_MEM_WAIT_S", "240"))
    orig = gpu_cycle.GpuLease.acquire

    def acquire(self, *a, **kw):
        r = orig(self, *a, **kw)
        t0 = time.time()
        while torch.cuda.mem_get_info()[0] / 2 ** 30 < need and time.time() - t0 < limit:
            time.sleep(5)
        print(f"[xa] lease held; {torch.cuda.mem_get_info()[0] / 2 ** 30:.1f} GB free after {time.time() - t0:.0f} s",
              flush=True)
        return r
    gpu_cycle.GpuLease.acquire = acquire
    from cam_live.eval.workshop import main as ws_main
    return ws_main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
