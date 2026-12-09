"""ADV-FAIR (Round 4): VCEN's own persistent-byte formula (DESIGN §3.2, V1 row) evaluated at the E-B12 budgets on base
E-B4 calib, declared schema, ~18 versions (P_used), versus the feasibility numbers DESIGN §3.3 item 2 quotes
("D_j <= 20 at 64 KB, 52 at 256 KB, 113 at 1 MB and 234 at 4 MB") and P12.1 ("At 64 KB: VCEN >= B-RP - 0.05").
Arithmetic only, no learner run.

V1 bytes = sum_j M_j [8(D(D+1)/2 + 2Dk_j + k_j + 1) + 8(d_c(d_c+1)/2 + d_c + 2) + S_bar 8 D k_j]   (versions)
         + J 8 W_p b (d + k)                                                            (pending windows)
         + J 8 M_j R_max                                                                (stream filters)
         + ledger (~100 B per transaction)                                              (DESIGN §3.2)
E-B4 calib: J = 3 slots, M_j = 6, k_j = 1, d_c = 4, d = 21, k = 3, b = 16; V1 knobs W_p = 4, R_max = 256 (§1.4);
S_bar = snapshots per version = ceil(log2 n_v), n_v ~ 2,560 / 6 rows.
"""
import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
J, Mj, kj, dc, d, k, b, Wp, Rmax = 3, 6, 1, 4, 21, 3, 16, 4, 256
n_v = 2560 / 6
Sbar = math.ceil(math.log2(n_v))
QUOTED = {65536: 20, 262144: 52, 1048576: 113, 4194304: 234}
EVENTS = 160


def version_bytes(D):
    return 8 * (D * (D + 1) / 2 + 2 * D * kj + kj + 1) + 8 * (dc * (dc + 1) / 2 + dc + 2) + Sbar * 8 * D * kj


window = J * 8 * Wp * b * (d + k)
filt = J * 8 * Mj * Rmax
ledger_versions_only = 100 * (J * Mj * (1 + Sbar))           # spawn + seal entries only
ledger_every_absorb = ledger_versions_only + 100 * J * EVENTS  # if every committed event per slot is a transaction


def max_D(budget, fixed):
    D = 0
    while J * Mj * version_bytes(D + 1) + fixed <= budget:
        D += 1
    return D


rows, out = [], []
for B, q in QUOTED.items():
    r = {"budget": B, "quoted_D_max": q,
         "D_max_versions_only": max_D(B, 0),
         "D_max_plus_window_filter": max_D(B, window + filt),
         "D_max_plus_window_filter_ledger_min": max_D(B, window + filt + ledger_versions_only),
         "D_max_plus_window_filter_ledger_per_absorb": max_D(B, window + filt + ledger_every_absorb),
         "fixed_terms_bytes": {"window": window, "filter": filt, "ledger_versions_only": ledger_versions_only,
                               "ledger_every_absorb": ledger_every_absorb}}
    rows.append(r)
    out.append(f"budget {B:>8d}: quoted D<= {q:>4d} | versions only {r['D_max_versions_only']:>4d} | + window & filter "
               f"{r['D_max_plus_window_filter']:>4d} | + ledger(min) {r['D_max_plus_window_filter_ledger_min']:>4d} | "
               f"+ ledger(per absorb) {r['D_max_plus_window_filter_ledger_per_absorb']:>4d}")
out.append(f"fixed terms (bytes): pending windows {window:.0f}, stream filters {filt:.0f}, ledger >= "
           f"{ledger_versions_only:.0f} (spawn+seal only) or {ledger_every_absorb:.0f} (one entry per slot per event)")
out.append(f"declared-schema per-slot D_j in DESIGN §3.3 table = 4 + 48 = 52: one version costs {version_bytes(52):.0f} B; "
           f"18 versions {18 * version_bytes(52):.0f} B; + window + filter = {18 * version_bytes(52) + window + filt:.0f} B")
# E-B8 memory multiples quoted in DESIGN §3.3 (VCEN statistics vs the calibration replay it is compared with)
for lab, v, rp in (("E-B8 h1000 tensor", 16.9e6, 313e3), ("E-B8 h10000 tensor", 37.9e6, 357e3),
                   ("E-B4 schema-free", 5.86e6, 341e3), ("E-B9 declared", 0.9e6, 385e3), ("E-B6", 466e3, 241e3)):
    out.append(f"{lab}: VCEN statistics / calibration replay bytes = {v / rp:.1f}x (DESIGN §3.3 numbers)")
print("\n".join(out))
open(os.path.join(HERE, "ADV-FAIR_on_VCEN_bytes.out"), "w").write("\n".join(out) + "\n")
json.dump(rows, open(os.path.join(HERE, "ADV-FAIR_on_VCEN_bytes.json"), "w"), indent=1)
