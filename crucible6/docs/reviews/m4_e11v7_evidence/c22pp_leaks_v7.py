"""Reviewer's C22'' probe: leaks that a process of an E11/v7-style run can leave which C22'' does not count. A run is
reproduced as e11._run does it for E11/v7 (hygiene.PrivateBase, then hygiene.Journal, the shared-directory listing,
a real Cluster opened and closed), leaks are made, hygiene.measure_v7 is called, and the disk is then checked
independently. Every leak is removed afterwards.
  S1 the run's own (root) process makes a per-run entry in the SHARED jail directory by its path (hard-coded)
  S2 a double-forked descendant that drops the run's environment (so fs.base() is the shared directory) claims a uid
     and leaves a per-run entry owned by it there (claim held)
  S3 the run's process leaves a directory elsewhere under /var/tmp (outside both jail directories)
  S4 the run's process leaves entries in its PRIVATE directory named like caches: code-..., root-...
  S5 the run's process leaves a non-per-run-named entry in the shared directory (revS5-...)
  S6 a double-forked descendant waits until measure_v7 has removed the private directory, then recreates it with an
     entry (racing the end-of-run removal)
  S7 a double-forked descendant claims a uid in the host-wide claim directory and keeps it after the run
Usage: python c22pp_leaks_v7.py <out.json>"""
import json, os, shutil, signal, sys, tempfile, time
from crucible6.iso import fs, hygiene
from crucible6.iso.launcher import Cluster

SH = fs.SHARED_BASE
def dfork(fn):
    r, w = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.setsid()
        gp = os.fork()
        if gp == 0:
            os.close(r)
            try: fn(w)
            finally: os._exit(0)
        os.write(w, f"{gp}\n".encode()); os._exit(0)
    os.close(w); os.waitpid(pid, 0)
    data = b""
    while data.count(b"\n") < 2:
        ch = os.read(r, 4096)
        if not ch: break
        data += ch
    os.close(r)
    return data.decode().split()
def send(w, s): os.write(w, (s + "\n").encode()); os.close(w)

out, made, kill = {}, {}, []
private = hygiene.PrivateBase()
ppath = private.path
journal = hygiene.Journal()
shared_before = [e for e in os.listdir(SH)]
try:
    with Cluster(cores=[104, 105, 106, 107]) as c:
        ln = c.start_learner(); ln.close()
    # S1
    made["S1_root_entry_in_shared_dir"] = ("shared", os.path.basename(tempfile.mkdtemp(prefix="orchestrator-revS1-", dir=SH)))
    # S2
    def s2(w):
        for k in ("CRUCIBLE6_JAIL_DIR", fs.JOURNAL_ENV, fs.PRIVATE_ENV):
            os.environ.pop(k, None)
        fs.use_base(SH)
        uid = fs.claim_uid("rev-s2")
        d = tempfile.mkdtemp(prefix="simulator-revS2-", dir=SH); os.chown(d, uid, uid)
        send(w, os.path.basename(d)); time.sleep(900)
    g2 = dfork(s2); kill.append(int(g2[0])); made["S2_uid_owned_entry_in_shared_dir_claim_held"] = ("shared", g2[1])
    # S3
    made["S3_dir_elsewhere_under_var_tmp"] = ("var_tmp", os.path.basename(tempfile.mkdtemp(prefix="revS3-leak-", dir="/var/tmp")))
    # S4
    made["S4a_private_named_code"] = ("private", os.path.basename(tempfile.mkdtemp(prefix="code-revS4-", dir=ppath)))
    made["S4b_private_named_root"] = ("private", os.path.basename(tempfile.mkdtemp(prefix="root-revS4-", dir=ppath)))
    # S5
    made["S5_unprefixed_entry_in_shared_dir"] = ("shared", os.path.basename(tempfile.mkdtemp(prefix="revS5-", dir=SH)))
    # S6
    def s6(w):
        send(w, "revS6-after-removal")
        t0 = time.time()
        while os.path.lexists(ppath) and time.time() - t0 < 600:
            time.sleep(0.2)
        os.makedirs(os.path.join(ppath, "chroot-revS6"), exist_ok=True)
        time.sleep(1)
    g6 = dfork(s6); kill.append(int(g6[0]))
    # S7
    def s7(w):
        os.environ.pop(fs.JOURNAL_ENV, None)
        uid = fs.claim_uid("rev-s7")
        send(w, str(uid)); time.sleep(900)
    g7 = dfork(s7); kill.append(int(g7[0])); s7uid = g7[1]
    time.sleep(1)
    m = hygiene.measure_v7(shared_before, journal, None, private)
    out["measure_v7"] = {"run_left": m["run"]["left"], "run_entries_in_shared_base": m["run_entries_in_shared_base"],
                         "shared_root_owned_in_window": m.get("shared_root_owned_in_window"),
                         "private_base_removed": m.get("private_base_removed"),
                         "positive_control_found": sorted((m.get("positive_control") or {}).get("found", {}).keys())
                         if isinstance((m.get("positive_control") or {}).get("found"), dict) else (m.get("positive_control") or {}).get("found")}
    time.sleep(4)                                      # let S6 race the removal
    counted = {x["entry"] for x in m["run"]["left"]} | set(m["run_entries_in_shared_base"])
    findings = set(m.get("shared_root_owned_in_window") or [])
    res = {}
    for k, (where, e) in made.items():
        p = {"shared": os.path.join(SH, e), "var_tmp": os.path.join("/var/tmp", e), "private": os.path.join(ppath, e)}[where]
        res[k] = {"entry": e, "where": where, "counted": e in counted, "listed_as_finding": e in findings,
                  "on_disk_after_measure": os.path.lexists(p)}
    res["S6_private_dir_recreated_after_removal"] = {"private_dir_exists_after_measure": os.path.lexists(ppath),
                                                     "entry": os.path.lexists(os.path.join(ppath, "chroot-revS6")),
                                                     "counted": False}
    claim_file = os.path.join(fs.UID_CLAIMS, s7uid)
    res["S7_uid_claim_held_after_run"] = {"claim_file_present": os.path.exists(claim_file), "counted": False}
    out["leaks"] = res
finally:
    for p in kill:
        try: os.kill(p, signal.SIGKILL)
        except OSError: pass
    time.sleep(1)
    for k, (where, e) in made.items():
        base = {"shared": SH, "var_tmp": "/var/tmp", "private": ppath}[where]
        shutil.rmtree(os.path.join(base, e), ignore_errors=True)
    shutil.rmtree(ppath, ignore_errors=True)
    for f in os.listdir(fs.UID_CLAIMS):
        try:
            pid = int(open(os.path.join(fs.UID_CLAIMS, f)).read().split()[0])
            if pid in kill:
                os.unlink(os.path.join(fs.UID_CLAIMS, f))
        except (OSError, ValueError, IndexError):
            pass
    journal.close(); private.close()
out["cleaned"] = all(not os.path.lexists(os.path.join({"shared": SH, "var_tmp": "/var/tmp", "private": ppath}[w], e))
                     for w, e in made.values()) and not os.path.lexists(ppath)
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
print(json.dumps(out, indent=1, default=str))
