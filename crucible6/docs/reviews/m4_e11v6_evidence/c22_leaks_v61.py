"""Reviewer's C22' probe: can a process of the run leave a per-run entry in the jail directory that C22' does not
attribute to the run? With a run journal open (hygiene.Journal) and a real Cluster opened and closed (journaled
activity), six leaks are made by processes of the run, then hygiene.attribute is asked; everything is removed after.
  L1 the run's own (root) process makes a per-run entry directly (tempfile.mkdtemp, not fs.per_run_dir)
  L2 a double-forked descendant that keeps the journal variable makes one through fs.per_run_dir, then exits
  L3 a double-forked descendant that drops the journal variable claims a uid (fs.claim_uid, unjournaled), makes an
     entry owned by it and stays alive (claim live)
  L4 the run claims a uid (journaled), makes an entry owned by it, releases the claim
  L5 a double-forked descendant that keeps the variable makes a root-owned entry directly, then exits
  L6 the run claims a uid (journaled, claim kept); a double-forked descendant without the variable makes an entry
     owned by that uid
Usage: python c22_leaks_v61.py <out.json>"""
import json, os, shutil, signal, sys, tempfile, time
from crucible6.iso import fs, hygiene
from crucible6.iso.launcher import Cluster

B = fs.base()
def dfork(fn):
    """Run fn() in a double-forked grandchild (new session, reparented); returns the grandchild pid."""
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.setsid()
        gp = os.fork()
        if gp == 0:
            os.close(r)
            try:
                fn(w)
            finally:
                os._exit(0)
        os.write(w, f"{gp}\n".encode()); os._exit(0)
    os.close(w); os.waitpid(pid, 0)
    data = b""
    while not data.endswith(b"\n") or data.count(b"\n") < 2:
        ch = os.read(r, 4096)
        if not ch:
            break
        data += ch
    os.close(r)
    return data.decode().split()

def send(w, s): os.write(w, (s + "\n").encode())

leaks, kill, claims = {}, [], []
out = {}
before = os.listdir(B)
j = hygiene.Journal()
try:
    with Cluster(cores=[104, 105, 106, 107]) as c:
        ln = c.start_learner(); ln.close()
    # L1
    leaks["L1_root_unjournaled_by_run"] = os.path.basename(tempfile.mkdtemp(prefix="chroot-revL1-", dir=B))
    # L2
    def l2(w):
        send(w, os.path.basename(fs.per_run_dir("inproc-revL2-")))
    g = dfork(l2); leaks["L2_journaled_by_double_forked"] = g[1]
    # L3
    def l3(w):
        os.environ.pop(fs.JOURNAL_ENV, None)
        uid = fs.claim_uid("rev-l3")
        d = tempfile.mkdtemp(prefix="simulator-revL3-", dir=B); os.chown(d, uid, uid)
        send(w, os.path.basename(d)); os.close(w)
        time.sleep(600)
    g3 = dfork(l3); leaks["L3_uid_claimed_by_unjournaled_double_forked_live"] = g3[1]; kill.append(int(g3[0]))
    # L4
    u4 = fs.claim_uid("rev-l4")
    d4 = tempfile.mkdtemp(prefix="verifier-revL4-", dir=B); os.chown(d4, u4, u4)
    fs.release_uid(u4); leaks["L4_uid_claimed_and_released"] = os.path.basename(d4)
    # L5
    def l5(w):
        send(w, os.path.basename(tempfile.mkdtemp(prefix="orchestrator-revL5-", dir=B)))
    g5 = dfork(l5); leaks["L5_root_unjournaled_by_double_forked"] = g5[1]
    # L6
    u6 = fs.claim_uid("rev-l6"); claims.append(u6)
    def l6(w):
        os.environ.pop(fs.JOURNAL_ENV, None)
        d = tempfile.mkdtemp(prefix="learner-revL6-", dir=B); os.chown(d, u6, u6)
        send(w, os.path.basename(d))
    g6 = dfork(l6); leaks["L6_owned_by_live_run_claim_made_by_unjournaled"] = g6[1]
    time.sleep(1)
    att = hygiene.attribute(j.records(), j.root_pid)
    left = {x["entry"]: x["why"] for x in att["run_left"]}
    out["leaks"] = {k: {"entry": e, "attributed": e in left, "why": left.get(e),
                        "classified_foreign": e in att["foreign_present"]} for k, e in leaks.items()}
    out["window_rule_v6_lists"] = {k: e in hygiene.window_rule(before) for k, e in leaks.items()}
    out["journal"] = att["journal"]
finally:
    for p in kill:
        try: os.kill(p, signal.SIGKILL)
        except OSError: pass
    time.sleep(0.5)
    for e in leaks.values():
        shutil.rmtree(os.path.join(B, e), ignore_errors=True)
    for u in claims:
        fs.release_uid(u)
    for f in os.listdir(os.path.join(B, "uid-claims")):           # the L3 grandchild's stale claim
        try:
            pid = int(open(os.path.join(B, "uid-claims", f)).read().split()[0])
            if pid in kill:
                os.unlink(os.path.join(B, "uid-claims", f))
        except (OSError, ValueError, IndexError):
            pass
    j.close()
out["cleaned"] = all(not os.path.lexists(os.path.join(B, e)) for e in leaks.values())
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps(out, indent=1))
