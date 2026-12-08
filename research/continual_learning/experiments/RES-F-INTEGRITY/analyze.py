"""Summarise RES-F-INTEGRITY (results/RES-F/INTEGRITY/integrity.json) into SUMMARY.md: per §17 closure item and
checker, counts of silent / caught / unaffected outcomes, with the one-sided 95% upper bound on the silent rate."""
from __future__ import annotations

import json
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "results", "RES-F", "INTEGRITY")

S17 = {
    "protected_value_locked": "protected value (locked bank entry)",
    "sealed_bank_unlocked_value": "sealed-bank UNLOCKED value read by protected inputs (H2 gap)",
    "query_encoder": "query encoder", "routing_threshold": "routing threshold", "normalisation_statistic":
    "input normalisation statistic", "running_statistic": "running statistic", "output_bias": "output bias",
    "positional_table": "positional table", "memory_address_keys": "memory addresses (keys)",
    "signature_constants": "signature constants (H2 gap: regenerated at import there)",
    "action_semantics": "action semantics", "output_decoder": "output decoder", "gate_rule": "gate rule (H2 gap)",
    "planner_configuration": "planner configuration", "temperature": "softmax temperature",
    "dependency_version": "dependency version (numpy version string)", "code_file": "read-path source file",
    "batch_size_protocol": "execution batch size (protocol)", "batch_size_caller": "caller batch sizes 1/7/64",
    "thread_count_inprocess": "thread count (in process, threadpool_limits 2)",
    "serialized_byte_flip": "serialised state: random bit flips",
    "serialized_forged_consistent_file": "serialised state: forged leaf, all in-file checksums recomputed",
    "serialized_forged_resealed_manifest": "serialised state: forged leaf + re-sealed manifest and references",
    "serialized_config_or_order_edit": "serialised state: config / protocol edit, reversed signature array",
    "fresh_process_reload": "fresh-process reload (same environment)",
    "env_numpy_dispatch_fresh": "environment: numpy SIMD dispatch AVX-512 -> AVX2 (fresh process)",
    "thread_count_fresh": "thread count 2 (fresh process)", "python_O_tampered_config": "python -O + tampered config",
}


def ub(k, n):
    """One-sided 95% Clopper-Pearson upper bound for k/n (k = 0: 1 - 0.05^(1/n))."""
    from scipy.stats import beta
    return 1.0 if k >= n else float(beta.ppf(0.95, k + 1, n - k))


def main():
    d = json.load(open(os.path.join(OUT, "integrity.json")))
    lines = ["# RES-F-INTEGRITY: adversarial integrity red team (DIRECTIVE §17) [EMP-ours]", "",
             "Outcome counts per mutation class. full = clr.protect closure manifest (+ checksummed state + lineage "
             "ledger); h2style = digest of LOCKED values + keys only (the H2 `locked_digest` analogue); probes = 64 "
             "registered output probes compared bitwise. silent = served without refusal or downgrade while some "
             "output bit differs from the unmutated reference; caught = refused (fail closed) or explicitly "
             "downgraded to tolerance with outputs inside it; unaffected = outputs bitwise identical. Fresh-process "
             "rows report how the child served. UB = one-sided 95% upper bound on the silent rate of the full checker.",
             ""]
    out = {}
    for kern in ("blasfree", "blas"):
        if kern not in d:
            continue
        lines += [f"## kernel: {kern}", "", "| §17 item / class | n | outputs changed | full | UB silent (full) | h2style | probes |",
                  "|---|---|---|---|---|---|---|"]
        for cls, v in d[kern].items():
            s = v["summary"]
            n = s.get("n", 0)

            def fmt(k):
                c = s.get(k)
                return ", ".join(f"{a} {b}" for a, b in sorted(c.items())) if c else "–"
            full = s.get("full") or s.get("full_without_ledger") or s.get("fresh")
            if "full_with_ledger" in s:
                fl = f"with ledger: {fmt('full_with_ledger')}; without: {fmt('full_without_ledger')}"
                k_sil = (s["full_with_ledger"] or {}).get("silent", 0)
            elif "fresh" in s:
                fl = fmt("fresh")
                k_sil = sum(c for kk, c in s["fresh"].items() if kk.startswith("served-bitwise-diff"))
            elif "full" in s:
                fl = fmt("full")
                k_sil = (s.get("full") or {}).get("silent", 0)
            else:
                fl = "without ledger: " + fmt("full_without_ledger")
                k_sil = (s.get("full_without_ledger") or {}).get("silent", 0)
            lines.append(f"| {S17.get(cls, cls)} | {n} | {s.get('outputs_changed', '–')} | {fl} | "
                         f"{ub(k_sil, n):.3f} | {fmt('h2style')} | {fmt('probes')} |")
            out.setdefault(kern, {})[cls] = {"summary": s, "silent_full": k_sil, "ub95": ub(k_sil, n)}
        lines.append("")
    tot = sum(v["silent_full"] for k in out.values() for v in k.values())
    nol = sum((v["summary"].get("full_without_ledger") or {}).get("silent", 0) for k in out.values()
              for c, v in k.items() if c == "serialized_forged_resealed_manifest")
    lines.append(f"Total silent outcomes for the full checker (with its lineage ledger) across all classes and both "
                 f"kernels: {tot}. Without the out-of-band ledger, a forger who re-seals the manifest and references "
                 f"inside the file is served silently in {nol} of the resealed-manifest trials: the in-file "
                 f"checksums alone cannot detect a fully consistent forgery.")
    json.dump(out, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    open(os.path.join(OUT, "SUMMARY.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
