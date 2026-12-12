"""Worker process for the round-2 concurrency audit of the structural-map store: merges episodes into one store.

usage: audit2_smap_worker.py <store_dir> <worker_id> <n_episodes> <start_file>
"""
import json
import os
import sys
import time
from pathlib import Path

from swm2.smap import SMapStore

H = "https://api.depot.test"


def steps(w: int, n: int):
    def api(method, path, obs, **kw):
        a = {"method": method, "url": H + path}
        for k in ("params", "body"):
            if k in kw:
                a[k] = json.dumps(kw[k])
        return ("api_fetch", a, True, json.dumps(obs))
    cid = f"cus_{w}{n:03d}"
    return [api("GET", "/customers", {"customers": [{"id": cid, "tier": "gold"}]}, params={"tier": "gold"}),
            api("GET", f"/customers/{cid}", {"id": cid, "tier": "gold", "owner_id": f"usr_{w}{n:03d}"}),
            api("POST", "/notes", {"id": f"note_{w}{n:03d}", "customer_id": cid}, body={"customer_id": cid, "text": "x"}),
            api("GET", f"/collection_w{w}/items", {"items": [{"id": f"itm_{w}{n:03d}"}]})]


def main() -> None:
    store, w, n, start = SMapStore(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    while not start.exists():
        time.sleep(0.001)
    for i in range(n):
        store.merge_episode(f"w{w}e{i}", steps(w, i))
    print(os.getpid(), "done")


if __name__ == "__main__":
    main()
