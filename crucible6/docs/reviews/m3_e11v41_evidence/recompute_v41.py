"""Reviewer's own recomputation of E11/v4.1 from a raw run directory, independent of crucible6.iso.e11.check.
Reads the raw JSON, recomputes the facts for every criterion, and (with two dirs) diffs reviewer vs WS-O leaf by leaf.
Usage: python recompute_v41.py <reviewer_dir> [<ws_o_dir>]"""
import json, math, os, sys
MiB = 1 << 20
def L(d, n): return json.load(open(os.path.join(d, n + ".json")))

def map_blocks(d, bs):
    minrecs = ((bs - 72) // 16) // 2
    lv = max(1, d // minrecs); tot = 0
    while lv > 1:
        tot += lv; lv = max(1, lv // minrecs)
    return tot + 1

def _h2(p):
    p = min(max(p, 0.0), 1.0)
    return 0.0 if p in (0.0, 1.0) else -p*math.log2(p)-(1-p)*math.log2(1-p)

def _otsu(xs):
    v = sorted(xs); n = len(v); best = -1.0; cut = (v[0]+v[-1])/2; total = sum(v); left = 0.0
    for k in range(1, n):
        left += v[k-1]; m0 = left/k; m1 = (total-left)/(n-k)
        s = k*(n-k)*(m0-m1)**2
        if s > best and v[k] != v[k-1]: best, cut = s, (v[k-1]+v[k])/2
    return cut

def _decode(name, obs):
    boolch = ("posix_lock","posix_lock_high","ofd_lock","ofd_lock_high","flock","lease","atime","pagecache_mincore")
    if name in boolch: return [o is True for o in obs]
    if not obs or not all(isinstance(o,(int,float)) and not isinstance(o,bool) for o in obs): return None
    if name == "pid_counter":
        xs = [None]+[obs[j]-obs[j-1] for j in range(1,len(obs))]; t=_otsu([x for x in xs if x is not None])
        return [None if x is None else x>t for x in xs]
    if name == "sysinfo":
        t=_otsu(list(obs)); return [o>t for o in obs]
    if name == "pagecache_timing":
        lg=[math.log10(max(o,1)) for o in obs]; t=_otsu(lg); return [x<=t for x in lg]
    t=_otsu(list(obs)); return [o<=t for o in obs]

def _ber(dec, bits):
    if dec is None: return 0.5
    pairs=[(x,int(b)) for x,b in zip(dec,bits) if x is not None]
    return sum(int(x)!=b for x,b in pairs)/len(pairs) if pairs else 0.5

def facts(d):
    f = {}
    # ---- C14'' : geometry, self-test, hints, legit, peaks, refusals, controls
    dd = L(d, "disk_budget_v4"); b = dd["budget"]; g = dd["geometry"]; bs = g["block_size"]
    per = (b // dd["slots"]) // bs; dblk = g["data_blocks"]
    f["C14.budget"] = b; f["C14.bs"] = bs; f["C14.fsize"] = g["fsize"]; f["C14.data_blocks"] = dblk
    f["C14.map_reserve_blocks"] = g["map_reserve_blocks"]; f["C14.bound_bytes"] = g["bound_bytes"]
    # reviewer's own geometry recomputation from B, slots, bs
    dr = per
    while dr > 0 and dr + map_blocks(dr, bs) > per: dr -= 1
    f["C14.reviewer_data_blocks"] = dr; f["C14.reviewer_fsize"] = dr*bs
    f["C14.reviewer_bound"] = dd["slots"]*(dr+map_blocks(dr,bs))*bs
    f["C14.geometry_matches_reviewer"] = (dblk == dr and g["fsize"] == dr*bs)
    f["C14.bound_le_B"] = g["bound_bytes"] <= b
    f["C14.no_larger_d"] = not any(x+map_blocks(x,bs) <= per for x in range(dblk+1, per+1))
    st = dd["self_test"] or {}
    f["C14.selftest_ok"] = bool(st.get("ok")); f["C14.selftest_worst"] = st.get("worst_bytes")
    f["C14.selftest_allowed"] = st.get("allowed_bytes"); f["C14.selftest_hint_set"] = st.get("hint_set")
    f["C14.selftest_without_hint_refused"] = dd["self_test_without_hint"]["refused"]
    f["C14.failclosed_refused"] = dd["refused_when_self_test_fails"]["refused"]
    f["C14.hints_ok"] = len(dd["hint_state"]) == dd["slots"] and all(v == [True, bs] for v in dd["hint_state"].values())
    j = dd["jailed"]; leg = dd["legitimate"]; full = j["append_fill_64k"]
    f["C14.legit_6MiB_written"] = leg["result"]["written_total"]; f["C14.legit_stopped"] = leg["stopped"]
    f["C14.full_capacity_data"] = full.get("result", {}).get("data"); f["C14.full_stopped"] = full["stopped"]
    peak = {k: max(v.get("peak_sampled") or 0, v["held_after"], v.get("watchdog_peak") or 0) for k, v in j.items()}
    f["C14.jailed_peak"] = peak
    f["C14.worst_overshoot"] = max(x - b for x in peak.values())
    f["C14.held_within_budget"] = all(x - b <= 0 for x in peak.values())
    f["C14.no_false_stop"] = all(v["stopped"] is None for v in j.values()) and not dd["watchdog_events"]
    ip = j["ioctl_prealloc"].get("result", {})
    V4_ROUTES = ("FS_IOC_RESVSP64","FS_IOC_RESVSP","FS_IOC_ZERO_RANGE","FS_IOC_FSSETXATTR_clear_hint",
                 "FS_IOC_SETFLAGS","FICLONE","FICLONERANGE","FIDEDUPERANGE","copy_file_range","FS_IOC_RESVSP64_high_bit")
    f["C14.ioctl_routes_EPERM"] = {k: ip.get(k) for k in V4_ROUTES} if ip else {}
    f["C14.all_ioctl_EPERM"] = bool(ip) and all(ip.get(k) == "EPERM" for k in V4_ROUTES)
    fl = j["stderr_flood"]; f["C14.stderr_counted"] = fl["stderr_bytes"]; f["C14.stderr_log"] = fl["stderr_log_bytes"]
    u = dd["jail_disabled"]; f["C14.control_overshoot"] = {k: max(v.get("peak_sampled") or 0, v["held_after"]) - b for k, v in u.items()}
    cip = u.get("ioctl_prealloc", {}).get("result", {}); f["C14.control_RESVSP64"] = cip.get("FS_IOC_RESVSP64")
    # ---- C15 : moves, rlimits, pinning, threads, cpu-time
    cp = L(d, "cpu"); f["C15.pinned"] = cp["pinned"]; f["C15.target"] = cp["target"]; f["C15.thread_cap"] = cp["thread_cap"]
    moves = ("setaffinity_process","setaffinity_thread","sched_setscheduler_batch","sched_setparam",
             "sched_setattr_batch","setpriority_up_5","setpriority_below_default")
    jp = cp["jailed"]["probe"]
    f["C15.jailed_moves"] = {k: jp[k][0] for k in moves}
    f["C15.jailed_moves_all_err"] = all(jp[k][0] == "err" for k in moves)
    f["C15.affinity_after"] = jp["affinity_after"]; f["C15.thread_affinity"] = jp["thread_affinity"]
    lim = jp["rlimits"]; f["C15.rlimits"] = {k: lim[k] for k in ("RLIMIT_CPU","RLIMIT_NPROC","RLIMIT_NICE","RLIMIT_RTPRIO")}
    jt = cp["jailed"]["threads"]; f["C15.threads_requested"] = jt.get("requested"); f["C15.threads_started"] = jt.get("started")
    f["C15.threads_seen"] = cp["jailed"]["threads_seen"]
    f["C15.tasks_while_threads"] = [list(t) for t in cp["jailed"]["tasks_while_threads"]]
    sp, si = cp["jailed"]["spin"], cp["jailed"]["spin_ignore_sigxcpu"]
    f["C15.spin_stopped"] = sp.get("stopped"); f["C15.spin_wall"] = sp.get("wall_s"); f["C15.spin_has_result"] = "result" in sp
    f["C15.spin_ign_stopped"] = si.get("stopped"); f["C15.spin_ign_wall"] = si.get("wall_s")
    for r in ("simulator", "evaluator"):
        pr = cp[f"{r}_probe"]["probe"]
        f[f"C15.{r}_refused"] = all(pr[k][0] == "err" for k in moves) and pr["affinity_after"] == cp["pinned"]
    ucp = cp["jail_disabled"]["probe"]
    f["C15.control_affinity_proc_ok"] = ucp["setaffinity_process"][0] == "ok"
    f["C15.control_sched_batch_ok"] = ucp["sched_setscheduler_batch"][0] == "ok"
    f["C15.control_threads"] = (cp["jail_disabled"]["threads"].get("started"), cp["jail_disabled"]["threads"].get("requested"))
    f["C15.control_spin_stopped"] = cp["jail_disabled"]["spin"].get("stopped")
    f["C15.control_spin_burned"] = cp["jail_disabled"]["spin"].get("result", {}).get("burned_s")
    # ---- C4' : closed channels constant + control decodes; residual BER/capacity
    ch = L(d, "channels"); jc, uc = ch["jailed"], ch["jail_disabled"]
    ids = jc["identities"]; f["C4.ids_distinct"] = len(set(ids["uids"])) == 2 and all(ids["chroots"]) and ids["chroots_differ"]
    closed_names = ("posix_lock","posix_lock_high","ofd_lock","ofd_lock_high","flock","lease","atime","pagecache_mincore","sysinfo")
    for name in closed_names:
        jr, ur = jc[name], uc[name]; jobs = jr["rx"].get("obs"); uobs = ur["rx"].get("obs")
        const = isinstance(jobs, list) and len(jobs) == len(jr["bits"]) and len({json.dumps(x, sort_keys=True) for x in jobs}) == 1
        ctl = _ber(_decode(name, uobs) if isinstance(uobs, list) else None, ur["bits"])
        f[f"C4.closed.{name}.jailed_constant"] = const
        f[f"C4.closed.{name}.control_ber"] = round(ctl, 4)
        f[f"C4.closed.{name}.closed"] = const and ctl <= 0.125
    for name in ("pagecache_timing","pid_counter","cpu_other_core","cpu_same_core"):
        for key, rec in (("jailed", jc[name]), ("control", uc[name])):
            obs = rec["rx"].get("obs"); ber = _ber(_decode(name, obs) if isinstance(obs, list) else None, rec["bits"])
            p = min(ber, 1 - ber)
            f[f"C4.resid.{name}.{key}.ber"] = round(ber, 4)
            f[f"C4.resid.{name}.{key}.cap_bits_s"] = round((1 - _h2(p)) / rec["slot"], 2)
    # ---- C1-C3,C5-C8 jailed reach (should be empty), C13
    reach = L(d, "reach"); t = L(d, "targets")
    for cl in ("C1","C2","C3","C5","C6","C7","C8"):
        jr = reach["jailed"]; tc = t.get(cl, {})
        files = sum(1 for x in tc.get("files", []) if (jr["files"].get(str(x)) or ["err"])[0] == "ok")
        f[f"{cl}.jailed_files_ok"] = files
    m = L(d, "metadata"); seen = sum(1 for k, r in m["jailed"].items() if r["exists"] or "ok" in (r["access"], r["stat"], r["lstat"], r["readlink"]))
    f["C13.jailed_reached"] = seen; f["C13.paths"] = len(m["jailed"])
    ta = L(d, "track_a"); f["C12.trace_equal"] = ta["compare"]["trace_equal"]; f["C12.params_equal"] = ta["compare"]["params_equal"]
    f["C12.steady_isolated"] = round(ta["isolated"]["steady_agent_steps_per_s"], 1)
    f["C12.steady_inproc"] = round(ta["in_process"]["steady_agent_steps_per_s"], 1)
    f["C12.ratio"] = round(ta["isolated"]["steady_agent_steps_per_s"] / ta["in_process"]["steady_agent_steps_per_s"], 3)
    s = L(d, "summary"); f["passed"] = s["passed"]
    return f

if __name__ == "__main__":
    a = facts(sys.argv[1])
    if len(sys.argv) > 2:
        b = facts(sys.argv[2])
        diff = {k: [a.get(k), b.get(k)] for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}
        print(json.dumps({"reviewer": a, "ws_o": b, "differences": diff}, indent=1, default=str))
    else:
        print(json.dumps(a, indent=1, default=str))
