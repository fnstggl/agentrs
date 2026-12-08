"""Checks for Thm 5.1 (b bits of persistent state cannot recall N independent k-bit facts: E[#correct] <=
(b + N)/k, and the sharper Fano form), an illustration that representable states != durable information
(least-squares associative memory: recovered mutual information per float32 parameter), and Prop 5.8
(statistical certification of 'n nines' needs ~ln(1/delta)/p failure-free trials)."""
import numpy as np
from common import check, info, finish, rng

R = rng(10)


def h2(p):
    p = np.clip(p, 1e-300, 1 - 1e-16)
    return -p * np.log2(p) - (1 - p) * np.log2(1 - p)


def fano_max_correct_fraction(b, N, k):
    """largest q = 1 - p with h(p) + p log2(2^k - 1) >= k - b/N (Fano + concavity); bisection"""
    target = k - b / N
    if target <= 0:
        return 1.0
    lo, hi = 0.0, 1 - 2.0 ** -k    # p in [0, 1-1/M]; LHS increasing in p on this range
    for _ in range(200):
        mid = (lo + hi) / 2
        if h2(mid) + mid * np.log2(2 ** k - 1) >= target:
            hi = mid
        else:
            lo = mid
    return 1 - hi


k, N, trials = 8, 400, 200
ok = True
for b in [0, 400, 800, 1600, 3200]:
    slots = b // k
    facts = R.integers(0, 2 ** k, size=(trials, N))
    # strategy 1: store first `slots` facts verbatim, guess the rest
    guess = R.integers(0, 2 ** k, size=(trials, N))
    rec1 = guess.copy(); rec1[:, :slots] = facts[:, :slots]
    c1 = (rec1 == facts).sum(1).mean()
    # strategy 2: hash table with overwrite (last writer wins)
    c2 = 0.0
    if slots > 0:
        for t in range(trials):
            h = R.integers(0, slots, size=N)
            last = {}
            for i in range(N):
                last[h[i]] = i
            winners = set(last.values())
            c2 += sum(1 for i in range(N) if i in winners) + sum(1 for i in range(N) if i not in winners and guess[t, i] == facts[t, i])
        c2 /= trials
    bound = (b + N) / k
    fano = fano_max_correct_fraction(b, N, k) * N
    ok &= c1 <= fano + 3 * np.sqrt(N) / trials ** 0.5 and c2 <= fano + 3 and fano <= bound + 1e-9
    info(f"b={b}: E[C] store-first={c1:.1f}, hash-overwrite={c2:.1f}, Fano bound={fano:.1f}, crude (b+N)/k={bound:.1f}, N={N}")
check("T5.1", "no strategy with b bits beats the Fano bound on E[#facts recalled]", "see INFO", "all strategies <= bound", ok)

# representable states vs durable information: least-squares associative memory, k-bit values as +-1 bits
d, kb = 64, 8
res = []
for N_ in [16, 32, 64, 96, 128, 192, 256, 512]:
    K = R.choice([-1.0, 1.0], size=(N_, d)); V = R.choice([-1.0, 1.0], size=(N_, kb))
    W = np.linalg.lstsq(K, V, rcond=None)[0]                  # joint (== exact incremental) LS memory
    p = (np.sign(K @ W) != V).mean()
    mi = N_ * kb * (1 - h2(p))                                  # bits recoverable through a BSC(p) per stored bit
    res.append((N_, p, mi / (d * kb)))
info("LS associative memory d=64: (N, bit error, recovered bits per float32 parameter): "
     + ", ".join(f"({a},{b_:.3f},{c:.2f})" for a, b_, c in res))
best = max(r[2] for r in res)
check("T5.1-illus", "durable information per float32 parameter (LS memory, sign readout)", float(best),
      "<< 32 bits (representable) ; exact recall only for N <= d", best < 32 and res[2][1] == 0.0)

# nines: zero-failure trials needed to certify failure prob <= p with confidence 1-delta
for p_, delta in [(1e-7, 0.05), (1e-12, 0.05)]:
    n_req = np.log(delta) / np.log1p(-p_)
    info(f"certify p<={p_:g} at 95%: n >= {n_req:.3e} failure-free i.i.d. trials (rule of three ~ {3/p_:.1e})")
n12 = np.log(0.05) / np.log1p(-1e-12)
check("P5.8", "12-nines needs ~3.0e12 failure-free i.i.d. trials at 95% confidence", f"{n12:.3e}", "within 1% of 2.996e12",
      abs(n12 / 2.9957e12 - 1) < 0.01)
finish()
