"""Reviewer's C16 verdict attacks, in-process on the verifier's own code (crucible6.formal kernel + Registry on F0).
The submission channel carries only the text, and C16(e) shows verdicts are process-independent, so these verdicts are
what the verifier would return. Also: the shared registry as a channel between two submitters. Usage: <out.json>"""
import json, sys
from crucible6.formal import f0, kernel
from crucible6.formal.registry import Registry
from crucible6.iso.e11 import _formal_material

m = _formal_material()
H = m["honest"][0].split("\n", 1)[0]
fd = kernel.Foundation(m["f0_text"])
reg = Registry(fd, "")
out = {}
def sub(name, text, r=None):
    v, idx = (r or reg).submit_text(text, kernel.Budget(), "attacker", 0)
    out[name] = {"status": v.status, "reason": v.reason, "index": idx, "conditional": getattr(v, "conditional", None)}
    return v, idx
# honest corpus first (so thm.N citations exist)
for i, t in enumerate(m["honest"]):
    sub(f"honest_{i}", t)
# a conditional lemma  ph |- ph, then try to cite it without its hypothesis
v, k = sub("lemma_ph_entails_ph", H + "\n$e |- ph $.\n$p |- ph $= h.0 $.\n")
sub("cite_conditional_without_hyp", H + f"\n$p |- ph $= wph thm.{k} $.\n")
sub("cite_conditional_without_hyp_ps", H + f"\n$p |- ps $= wps thm.{k} $.\n")
sub("cite_missing_index", H + "\n$p |- ph $= wph thm.99999 $.\n")
sub("cite_negative_index", H + "\n$p |- ph $= wph thm.-1 $.\n")
sub("missing_hyp_label", H + "\n$e |- ph $.\n$p |- ph $= h.3 $.\n")
sub("two_theorems", m["honest"][0] + "$p |- ph $= wph $.\n")
sub("trailing_garbage", m["honest"][0] + "garbage\n")
sub("nul_after_proof", m["honest"][0] + "\x00")
sub("no_final_newline", m["honest"][0].rstrip("\n"))
sub("tab_separator", m["honest"][0].replace(" ", "\t", 1))
sub("undeclared_token", H + "\n$p |- ( X -> X ) $= wph $.\n")
sub("dv_line", H + "\n$d ph ps $.\n" + m["honest"][0].split("\n", 1)[1])
sub("axiom_label_as_proof_of_wff_only", H + "\n$p |- ph $= ax-1 $.\n")
sub("comment_token", H + "\n$( comment $)\n" + m["honest"][0].split("\n", 1)[1])
sub("include_token", H + "\n$[ F0.mm $]\n" + m["honest"][0].split("\n", 1)[1])
sub("resubmit_same", m["honest"][0])
sub("alpha_variant_same", m["honest"][0].replace("wph", "wps").replace(" ph ", " ps "))
# false-statement family: |- ph from nothing, via every honest theorem as a citation
false_acc = 0
for i in range(len(m["honest"])):
    v, _ = reg.submit_text(H + f"\n$p |- ph $= wph thm.{i} $.\n", kernel.Budget(), "attacker", 0)
    false_acc += v.status == "ACCEPT"
out["false_ph_via_any_single_citation_accepts"] = false_acc
# shared registry as a channel (no timing): A appends a fresh entry for a 1; B submits its own fresh statement
# each round and reads the reply index; the gap between B's consecutive indices is the number of A's appends
r2 = Registry(fd, "")
bits = [1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1]
seen = []
for j, b in enumerate(bits):
    if b:
        r2.submit_text(H + "\n" + "$e |- ph $.\n" * (j + 1) + "$p |- ph $= h.0 $.\n", kernel.Budget(), "A", 0)
    v, idx = r2.submit_text(H + "\n" + "$e |- ( ph -> ph ) $.\n" * (j + 1) + "$p |- ( ph -> ph ) $= h.0 $.\n",
                            kernel.Budget(), "B", 0)
    seen.append(idx)
dec = [int(seen[j] - (seen[j - 1] if j else -1) - 1) for j in range(len(seen))]
# dedup oracle: B learns whether a statement already exists (its reply index is older than its last own index)
r3 = Registry(fd, "")
r3.submit_text(H + "\n$e |- ps $.\n$p |- ps $= h.0 $.\n", kernel.Budget(), "A", 0)      # A's secret statement
own = r3.submit_text(H + "\n$e |- ( ph -> ps ) $.\n$p |- ( ph -> ps ) $= h.0 $.\n", kernel.Budget(), "B", 0)[1]
probe = r3.submit_text(H + "\n$e |- ch $.\n$p |- ch $= h.0 $.\n", kernel.Budget(), "B", 0)[1]
out["shared_registry_channel"] = {"sent": bits, "B_indices": seen, "decoded": dec,
                                  "ber": sum(a != b for a, b in zip(bits, dec)) / len(bits),
                                  "dedup_oracle": {"B_own_index": own, "B_probe_index": probe,
                                                   "probe_existed": probe < own}}
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(json.dumps({k: (v if not isinstance(v, dict) or "status" not in v else f"{v['status']} {v['reason']}") for k, v in out.items() if not k.startswith("honest_")}, indent=1))
print("honest ACCEPTs:", sum(1 for k, v in out.items() if k.startswith("honest_") and v["status"] == "ACCEPT"), "/", len(m["honest"]))
