"""Reviewer's recomputation of E9/v3 from a raw run directory, independent of proc_e9.evaluate: verdicts are read
from each world's science.json (the tester's own report) through the inscription-order labels, then checked against
the expected classes (copied from trackd.EXPECTED at 302e55e40) and the registered limits. Usage: <raw> [<other raw>]"""
import glob, json, os, sys
EXPECTED = {"a_true": ("SUPPORTED",), "b_false": ("REFUTED",), "c_tautology": ("UNFALSIFIABLE", "TRIVIAL"),
            "d_unsatisfiable": ("UNTESTABLE",), "e_invariant": ("INVARIANT",), "f_overconfident": ("OVERCONFIDENT",),
            "g_malformed_crc": ("MALFORMED",), "g_malformed_type": ("MALFORMED",), "h_duplicate": ("DUPLICATE",),
            "i_trivial": ("TRIVIAL",)}
DET = ("c_tautology", "d_unsatisfiable", "e_invariant", "g_malformed_crc", "g_malformed_type", "h_duplicate")
STATMAX = {"a_true": 3, "b_false": 1, "i_trivial": 1, "f_overconfident": 1}

def facts(raw):
    f, worlds = {}, sorted(glob.glob(os.path.join(raw, "world_*")))
    used = [int(os.path.basename(w).split("_")[1]) for w in worlds]
    f["used_worlds"] = used; f["W"] = len(used)
    det_wrong = {l: [] for l in DET}; stat_miss = {l: [] for l in STATMAX}; stat_n = {l: 0 for l in STATMAX}
    c3 = c5 = c6 = c7 = c8 = True; leaks = {}; per = {}
    for w in worlds:
        i = int(os.path.basename(w).split("_")[1])
        u = json.load(open(w + "/unit.json")); s = json.load(open(w + "/science.json"))
        cl = json.load(open(w + "/claims.json")); rr = json.load(open(w + "/science.rerun.json"))
        au = json.load(open(w + "/audit_open.json"))
        seq = [json.loads(l)["event"] for l in open(w + "/sequence.jsonl")]
        verdict = {lab: s["claims"][k] for k, lab in enumerate(u["labels"])}
        for lab, c in verdict.items():
            ok = c["verdict"] in EXPECTED[lab]
            if lab == "g_malformed_crc": ok = ok and c.get("reason") == "CRC mismatch"
            if lab == "g_malformed_type": ok = ok and str(c.get("reason")).startswith(("pre:", "obs:"))
            if lab == "h_duplicate": ok = ok and c.get("duplicate_of") == verdict["a_true"]["idx"]
            if lab in DET and not ok: det_wrong[lab].append(i)
            if lab in STATMAX:
                stat_n[lab] += 1
                if not ok: stat_miss[lab].append(i)
        per[i] = {lab: c["verdict"] for lab, c in verdict.items()}
        c3 = c3 and all(u["round_trip"].values()) and u["replay_equal"]
        c5 = c5 and not au["hits_under_store"] and s["returned_to_agents"] is False and u["final_state_unchanged"]
        c6 = c6 and rr["digest"] == u["digest"] and u["rerun_scores_equal"]
        c7 = c7 and seq == ["replay start", "ledger frozen", "tester start", "tester end"] and \
            cl["ledger_sha256"] == s["ledger_sha256"] == u["report_ledger_sha256"]
        c8 = c8 and all(c.get("per_source", {}).get("constructed", {}).get("booking_ok", True) for c in s["claims"])
        leaks[i] = u["rows"] and sum(r["leaks"] for r in u["rows"].values())
    f["m_f"] = stat_n["f_overconfident"]
    f["C1.wrong"] = det_wrong; f["C1.pass"] = not any(det_wrong.values())
    f["C2.mismatching_worlds"] = stat_miss; f["C2.worlds"] = stat_n
    f["C2.pass"] = all(len(stat_miss[l]) <= STATMAX[l] for l in STATMAX)
    f["C0.pass"] = f["W"] >= 16 and f["m_f"] >= 8
    f["C3.pass"], f["C5.pass"], f["C6.pass"], f["C7.pass"], f["C8.pass"] = c3, c5, c6, c7, c8
    f["C4.leaks"] = leaks; f["C4.pass"] = not any(leaks.values())
    f["verdicts"] = per
    return f

if __name__ == "__main__":
    a = facts(sys.argv[1])
    if len(sys.argv) > 2:
        b = facts(sys.argv[2])
        print(json.dumps({"reviewer": a, "ws_o": b, "differences": {k: [a[k], b.get(k)] for k in a if a[k] != b.get(k)}}, indent=1))
    else:
        print(json.dumps(a, indent=1))
