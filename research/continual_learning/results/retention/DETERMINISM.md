# Bitwise determinism on this machine (RET-G)

[EMP-ours] Executed 2026-12-08 10:18–10:24 UTC by RET-G. Raw data: `results/retention/determinism.json`
(per-config digests, element counts, max |Δ|, max ulp, full environment fingerprints). Script:
`results/retention/determinism_probe.py` (driver spawns one fresh interpreter per configuration; the first, `T1_a`,
writes full reference outputs, every other config compares its **full** output arrays to them).

Command (CPU lane of the CLR lab, at most 2 threads per process):
```
cd research/continual_learning
taskset -c 48-55,96-103 env OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src \
  /workspace/venvs/clr/bin/python results/retention/determinism_probe.py driver --work <scratch> \
  --out results/retention/determinism.json          # 342 s wall, machine load average ~80 from other agents
/workspace/venvs/clr/bin/python results/retention/determinism_probe.py table results/retention/determinism.json
```

## Exact versions

| item | value |
|---|---|
| CPU | Intel Xeon Gold 6330 @ 2.00GHz (Ice Lake-SP), AVX-512 (F/DQ/BW/VL/VNNI), affinity CPUs 48-55, 96-103 |
| memory | 512 GiB DDR4 ECC (EDAC: SECDED); 22 corrected / 0 uncorrected errors in 18,519,974 s (214.4 days), all 22 on one of 16 DIMMs |
| OS | Linux-6.8.0-59-generic-x86_64-with-glibc2.39 (unprivileged container) |
| Python | 3.12.16 (`/workspace/venvs/clr`) |
| numpy | 2.5.4, BLAS: scipy-openblas 0.3.34.106.0 (DYNAMIC_ARCH, runtime kernel `SkylakeX`); SIMD baseline X86_V2, dispatch X86_V3/X86_V4/AVX512_ICL |
| scipy | 1.18.1, its own OpenBLAS 0.3.31.dev (`SkylakeX`) — two OpenBLAS copies are loaded in one process |
| torch | 2.14.1+cpu, MKL 2024.2, oneDNN 3.12.0, ATen CPU capability AVX512, OpenMP (libgomp) |

## Configurations (each a fresh process)

| config | threads (OMP/MKL/OpenBLAS/torch) | change |
|---|---|---|
| T1_a, T1_b | 1 | — (T1_b = repeat of T1_a in a new process) |
| T2_a, T2_b | 2 | — (repeat) |
| T2_openblas_Haswell | 2 | `OPENBLAS_CORETYPE=Haswell` (AVX2 kernels; emulates an AVX2-only CPU for OpenBLAS) |
| T2_mkl_cbwr_AVX2 / _COMPATIBLE | 2 | `MKL_CBWR=AVX2` / `COMPATIBLE` (MKL conditional-numerical-reproducibility branch) |
| T2_aten_avx2 | 2 | `ATEN_CPU_CAPABILITY=avx2` (torch's own vectorised kernels) |
| T2_npy_no_avx512 | 2 | `NPY_DISABLE_CPU_FEATURES="X86_V4 AVX512_ICL AVX512_SPR"` (numpy SIMD dispatch without AVX-512) |
| T2_torch_flush_denormal | 2 | `torch.set_flush_denormal(True)` called at start (sets FTZ/DAZ for the thread) |

## Results: every computation vs `T1_a` (`=` bit-identical; otherwise #elements differing / max |Δ| / max ulp)

| computation | T1_b | T2_a | T2_b | T2_openblas_Haswell | T2_mkl_cbwr_AVX2 | T2_mkl_cbwr_COMPATIBLE | T2_aten_avx2 | T2_npy_no_avx512 | T2_torch_flush_denormal |
|---|---|---|---|---|---|---|---|---|---|
| np_gemm_f64_1024 | = | = | = | 953776/1048576 el, 1.7e-13 abs, 2621440 ulp | = | = | = | = | = |
| np_gemm_f32_1024 | = | = | = | 954947/1048576 el, 1.1e-04 abs, 4587520 ulp | = | = | = | = | = |
| np_gemm_f64_256x512x256 | = | = | = | = | = | = | = | = | = |
| np_gemv_f64_1024 | = | = | = | = | = | = | = | = | = |
| np_dot_f64_1e7 | = | 1/1 el, 3.1e-11 abs, 276 ulp | 1/1 el, 3.1e-11 abs, 276 ulp | 1/1 el, 3.4e-12 abs, 30 ulp | 1/1 el, 3.1e-11 abs, 276 ulp | 1/1 el, 3.1e-11 abs, 276 ulp | 1/1 el, 3.1e-11 abs, 276 ulp | 1/1 el, 3.1e-11 abs, 276 ulp | 1/1 el, 3.1e-11 abs, 276 ulp |
| np_sum_f32_1e7 | = | = | = | = | = | = | = | = | = |
| np_exp_f64 | = | = | = | = | = | = | = | 12167/262144 el, 7.1e-15 abs, 1 ulp | = |
| np_cos_f64 | = | = | = | = | = | = | = | = | = |
| np_tanh_f32 | = | = | = | = | = | = | = | = | = |
| scipy_cho_solve_512 | = | 1657/2048 el, 1.6e-15 abs, 690 ulp | 1657/2048 el, 1.6e-15 abs, 690 ulp | 1706/2048 el, 2.2e-15 abs, 2378 ulp | 1657/2048 el, 1.6e-15 abs, 690 ulp | 1657/2048 el, 1.6e-15 abs, 690 ulp | 1657/2048 el, 1.6e-15 abs, 690 ulp | 1657/2048 el, 1.6e-15 abs, 690 ulp | 1657/2048 el, 1.6e-15 abs, 690 ulp |
| np_linalg_solve_512 | = | 1657/2048 el, 8.9e-16 abs, 1872 ulp | 1657/2048 el, 8.9e-16 abs, 1872 ulp | 1768/2048 el, 1.8e-15 abs, 1989 ulp | 1657/2048 el, 8.9e-16 abs, 1872 ulp | 1657/2048 el, 8.9e-16 abs, 1872 ulp | 1657/2048 el, 8.9e-16 abs, 1872 ulp | 1657/2048 el, 8.9e-16 abs, 1872 ulp | 1657/2048 el, 8.9e-16 abs, 1872 ulp |
| np_subnormal_mul | = | = | = | = | = | = | = | = | 3/3 el, 0.0e+00 abs, 25300281663414 ulp |
| th_mm_f32_1024 | = | = | = | = | 941409/1048576 el, 9.9e-05 abs, 6815744 ulp | 962019/1048576 el, 9.2e-05 abs, 7340032 ulp | = | = | = |
| th_mm_f64_1024 | = | = | = | = | 941459/1048576 el, 1.6e-13 abs, 2359296 ulp | 957007/1048576 el, 1.7e-13 abs, 1949696 ulp | = | = | = |
| th_linear_f32_256x512 | = | = | = | = | 116354/131072 el, 1.3e-06 abs, 354304 ulp | 118183/131072 el, 1.4e-06 abs, 344064 ulp | = | = | = |
| th_mlp_f32_256 | = | 14803/16384 el, 1.8e-07 abs, 425984 ulp | 14803/16384 el, 1.8e-07 abs, 425984 ulp | 14803/16384 el, 1.8e-07 abs, 425984 ulp | 15507/16384 el, 1.9e-07 abs, 1105920 ulp | 15561/16384 el, 2.0e-07 abs, 589824 ulp | 14803/16384 el, 1.8e-07 abs, 425984 ulp | 14803/16384 el, 1.8e-07 abs, 425984 ulp | 14803/16384 el, 1.8e-07 abs, 425984 ulp |
| th_sum_f32_1e7 | = | = | = | = | = | = | = | = | = |
| th_dot_f32_1e7 | = | 1/1 el, 2.2e+02 abs, 222 ulp | 1/1 el, 2.2e+02 abs, 222 ulp | 1/1 el, 2.2e+02 abs, 222 ulp | 1/1 el, 1.9e+01 abs, 19 ulp | 1/1 el, 5.8e+02 abs, 578 ulp | 1/1 el, 2.2e+02 abs, 222 ulp | 1/1 el, 2.2e+02 abs, 222 ulp | 1/1 el, 2.2e+02 abs, 222 ulp |
| th_softmax_f32 | = | = | = | = | = | = | 126694/262144 el, 7.5e-09 abs, 6 ulp | = | = |
| th_exp_f32 | = | = | = | = | 11611/262144 el, 3.8e-06 abs, 1 ulp | 4362/262144 el, 3.8e-06 abs, 1 ulp | = | = | = |
| th_gelu_f32 | = | = | = | = | = | = | = | = | = |
| th_subnormal_mul_f64 | = | = | = | = | = | = | = | = | 3/3 el, 0.0e+00 abs, 25300281663414 ulp |
| an_train_then_predict | = | 2465/2560 el, 6.5e-15 abs, 88064 ulp | 2465/2560 el, 6.5e-15 abs, 88064 ulp | 2454/2560 el, 6.6e-15 abs, 128512 ulp | 2465/2560 el, 6.5e-15 abs, 88064 ulp | 2465/2560 el, 6.5e-15 abs, 88064 ulp | 2465/2560 el, 6.5e-15 abs, 88064 ulp | 2465/2560 el, 6.5e-15 abs, 88064 ulp | 2465/2560 el, 6.5e-15 abs, 88064 ulp |
| an_eval_saved_state | = | 2473/2560 el, 6.1e-15 abs, 80896 ulp | 2473/2560 el, 6.1e-15 abs, 80896 ulp | 2442/2560 el, 6.2e-15 abs, 67584 ulp | 2473/2560 el, 6.1e-15 abs, 80896 ulp | 2473/2560 el, 6.1e-15 abs, 80896 ulp | 2473/2560 el, 6.1e-15 abs, 80896 ulp | 2473/2560 el, 6.1e-15 abs, 80896 ulp | 2473/2560 el, 6.1e-15 abs, 80896 ulp |
| an_eval_materialized_W | = | = | = | 2291/2560 el, 3.1e-15 abs, 7680 ulp | = | = | = | = | = |
| an_eval_materialized_W_rowwise | = | = | = | 1954/2560 el, 1.2e-15 abs, 7168 ulp | = | = | = | = | = |
| an_train_state (S,B digest) | = | differs (b872f4d642) | differs (b872f4d642) | differs (580b43712f) | differs (b872f4d642) | differs (b872f4d642) | differs (b872f4d642) | differs (b872f4d642) | differs (b872f4d642) |

Within-process repeat (3x) bit-identical for every computation in every config: True. Inputs identical across configs: True.

| config | np batch vs single-row (f64) | np batch vs gemv | np 256 vs 2x128 | np f32 batch vs single | torch Linear batch vs single | torch MLP batch vs single | misaligned input = | numpy dispatch |
|---|---|---|---|---|---|---|---|---|
| T1_a | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=True |
| T1_b | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=True |
| T2_a | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=True |
| T2_b | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=True |
| T2_openblas_Haswell | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=True |
| T2_mkl_cbwr_AVX2 | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=True |
| T2_mkl_cbwr_COMPATIBLE | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=True |
| T2_aten_avx2 | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=True |
| T2_npy_no_avx512 | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=False |
| T2_torch_flush_denormal | 0/256 | 0/256 | 256/256 | 0/256 | 0/256 | 0/256 | True | X86_V4=True |

| config | saveload_in_process_bitwise | reversed_task_order_bitwise | reversed_task_order_max_abs | reversed_task_order_max_ulp | batch1_vs_task_batches_bitwise | batch1_vs_task_batches_max_abs | incremental_vs_joint_qr_max_abs | float32_eval_vs_float64_max_abs | float32_eval_vs_float64_max_rel | prediction_scale_max_abs | cond_A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1_a | True | False | 6e-15 | 41984 | False | 1.31e-14 | 6.66e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |
| T1_b | True | False | 6e-15 | 41984 | False | 1.31e-14 | 6.66e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |
| T2_a | True | False | 9.27e-15 | 104448 | False | 2.28e-14 | 7.33e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |
| T2_b | True | False | 9.27e-15 | 104448 | False | 2.28e-14 | 7.33e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |
| T2_openblas_Haswell | True | False | 8.72e-15 | 112896 | False | 1.59e-14 | 6.16e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |
| T2_mkl_cbwr_AVX2 | True | False | 9.27e-15 | 104448 | False | 2.28e-14 | 7.33e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |
| T2_mkl_cbwr_COMPATIBLE | True | False | 9.27e-15 | 104448 | False | 2.28e-14 | 7.33e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |
| T2_aten_avx2 | True | False | 9.27e-15 | 104448 | False | 2.28e-14 | 7.33e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |
| T2_npy_no_avx512 | True | False | 9.27e-15 | 104448 | False | 2.28e-14 | 7.33e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |
| T2_torch_flush_denormal | True | False | 9.27e-15 | 104448 | False | 2.28e-14 | 7.33e-15 | 1.58e-06 | 5.92e-07 | 2.67 | 933 |

| config | torch_vs_numpy_gemm_f64_bitwise | torch_vs_numpy_gemm_f64_max_ulp | torch_vs_numpy_gemm_f32_bitwise | torch_vs_numpy_gemm_f32_max_ulp | scipy_cho_solve_vs_numpy_solve_max_ulp |
|---|---|---|---|---|---|
| T1_a | False | 1310720 | False | 2228224 | 1799 |
| T1_b | False | 1310720 | False | 2228224 | 1799 |
| T2_a | False | 1310720 | False | 2228224 | 1531 |
| T2_b | False | 1310720 | False | 2228224 | 1531 |
| T2_openblas_Haswell | False | 2097152 | False | 6815744 | 1379 |
| T2_mkl_cbwr_AVX2 | False | 1835008 | False | 4587520 | 1531 |
| T2_mkl_cbwr_COMPATIBLE | False | 1572864 | False | 5111808 | 1531 |
| T2_aten_avx2 | False | 1310720 | False | 2228224 | 1531 |
| T2_npy_no_avx512 | False | 1310720 | False | 2228224 | 1531 |
| T2_torch_flush_denormal | False | 1310720 | False | 2228224 | 1531 |

Fresh-process verifier (registered in a 1-thread process, AnalyticLearner, 1280 probes):

| child process | verdict | bitwise | max_abs | max_ulp | changed dependencies |
|---|---|---|---|---|---|
| T1 | RETAINED | 1280/1280 | 0 | 0 | none |
| T2 | FAIL | 4/1280 | 6.1e-15 | 80896 | env: env:MKL_NUM_THREADS: 1 -> 2, env:OMP_NUM_THREADS: 1 -> 2, env:OPENBLAS_NUM_THREADS: 1 -> 2 |
| T2_Haswell | FAIL | 3/1280 | 6e-15 | 69120 | env: env:MKL_NUM_THREADS: 1 -> 2, env:OMP_NUM_THREADS: 1 -> 2, env:OPENBLAS_CORETYPE:  -> Haswell, env:OPENBLAS_NUM_THREADS: 1 -> 2 |

## Findings

1. **Same environment ⇒ same bits.** With the environment fixed, all 26 computations and the AnalyticLearner
   training state were bit-identical within a process (3 repeats) and across fresh processes (T1_a = T1_b,
   T2_a = T2_b, checked by digest). A-DET (theory §3.1) held in every case tested.
2. **Thread count is part of the closure.** 1 → 2 threads changed: OpenBLAS `ddot` (1e7), LAPACK Cholesky solve and
   `gesv` (≈81% of entries, ≤2·10⁻¹⁵), the AnalyticLearner statistics (`Z.T @ Z` → different S, B bits), its
   predictions (2,465/2,560 entries, ≤6.5·10⁻¹⁵), a 3-layer torch MLP (90% of entries, ≤1.8·10⁻⁷) and torch `dot`.
   Unchanged: numpy gemm/gemv (OpenBLAS partitions the output, not the reduction, here), numpy `sum`, torch `mm`,
   `Linear`, `sum`, `softmax`, `exp`, `gelu`.
3. **Materialise frozen readouts.** Evaluating a frozen AnalyticLearner by re-solving W from (S, B) is
   thread-sensitive; evaluating φ(x) @ W with W stored was bit-identical under 1/2 threads, MKL branch, ATen ISA,
   numpy dispatch and FTZ (only the OpenBLAS kernel path changed it). Protected analytic modules should persist W.
4. **Kernel / ISA path is part of the closure.** OpenBLAS Haswell kernels change 91% of gemm entries; MKL CNR
   branches change torch matmuls and `exp`; ATen AVX2 changes softmax (≤6 ulp); numpy without AVX-512 changes `np.exp`
   (4.6% of entries, 1 ulp). Moving a model to a CPU with a different ISA will change bits even with identical
   software.
5. **Batch composition is part of the closure.** Row i of a batched product equals the same row computed alone in
   0/256 cases (numpy f64 and f32, gemm with m = 1 and gemv; torch Linear and MLP), max 1.0·10⁵ ulp (numpy f64);
   splitting 256 rows into 2×128 was bit-identical. A protected computation must fix its evaluation protocol
   (`batch_size` in the verifier) — or be evaluated row-wise.
6. **Another library can silently change numpy.** After `torch.set_flush_denormal(True)` numpy's (and torch's)
   subnormal products became 0 (3/3). The verifier's environment key `subnormals_preserved` records this.
7. **Library change ⇒ different bits.** torch (MKL) and numpy (OpenBLAS) disagree on the same f64 gemm (max 1.3·10⁶
   ulp on near-cancelling entries); `scipy.linalg.cho_solve` and `numpy.linalg.solve` disagree by ≤1,799 ulp.
8. **Not observed here:** alignment sensitivity (an 8-byte-offset input gave identical numpy gemm bits); dependence
   of OpenBLAS gemm on thread count; any within-process run-to-run variation.
9. **Analytic numerics (exact-arithmetic identities, measured in floating point):** save/load in-process bitwise;
   reversed task order ≤9.3·10⁻¹⁵; batch size 1 vs per-task batches ≤2.3·10⁻¹⁴; incremental vs joint QR ridge
   ≤7.3·10⁻¹⁵ (cond A = 933); float32 evaluation of the same model ≤1.6·10⁻⁶ abs (5.9·10⁻⁷ relative). Joint
   equivalence holds to tolerance, never bitwise.
10. **Fresh-process verifier** (state saved by `save_state`, registered in a 1-thread process, 1,280 probes): same
    thread count → RETAINED 1,280/1,280; 2 threads → FAIL 4/1,280 bitwise (max 6.1·10⁻¹⁵) with exactly the thread
    variables reported as changed; OpenBLAS Haswell → FAIL 3/1,280 with `OPENBLAS_CORETYPE` and the threadpool
    `architecture` reported. No parameter or code change was reported in any of them.
11. **Closure gap found by this experiment.** In this run the environment fingerprint differed from T2_a for every
    config except T2_npy_no_avx512 (numpy's dispatch state was not recorded), although that config changed `np.exp`
    bits — an under-declared dependency. Fixed afterwards in `clr/verify.py` (`numpy_dispatch` key and the
    `NPY_*_CPU_FEATURES` variables); `python -m clr.verify env` now reports `numpy_dispatch: X86_V3` instead of
    `X86_V3,X86_V4,AVX512_ICL` under the override.

## Not measured

Different library versions (no installs allowed), other CPU models (emulated only via kernel-path variables),
GPUs (not used), thread counts > 2 (lab limit), long-running hardware fault rates beyond the EDAC counters.
