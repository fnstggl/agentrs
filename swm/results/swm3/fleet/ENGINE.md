# The batched engine (`swm/src/swm2/fleet`)

Infrastructure, not a scientific result. Written by Claude; nothing here is a discovery of a learned system.

**What it is.** The three nested processes of `investigation/nested.py` with a researcher dimension R and a problem dimension B on every tensor. The backward pass of the small networks is written out, so a derivative through a whole training run is one backward pass, and eight update steps can be compiled as one pure function.

**Proofs** (`tests/swm2/fleet/test_engine.py`, 19 tests, CPU and GPU):

| Property | Result |
|---|---|
| loss and meta-gradient equal `nested.py` (0, 1, 2 trials; with and without kept-out rows), 64 bits | loss within 1e-9, gradient within 1e-6 relative, on both devices |
| written-out gradient and its derivative equal autograd | within 1e-11 |
| level 3 gradient equals a finite difference | within 1e-5 relative with a true clamp. With `rule.hold`, which passes a gradient on purpose where a clamp has none, the two differ by 2 to 14%: this is a bias of the method, not of the port |
| rows are independent | one row replaced by nan and another problem set: all other rows bit-identical; the same researcher in another row gives identical numbers |
| CPU against GPU, 64 bits | losses within 1e-8 |
| kept-out and judging rows reach no gradient | asserted per step |
| a long edit stopped, written to disk and continued | bit-identical; losing the moments is detected |
| compiled against reference path, 32 bits | gradient within 3e-7 relative |

**Speed** (CPU = the same batched engine on one core of this machine; the reference code needs 0.121 s for an ordinary step with 8 problems and 2.86 s for a deep one, so it is about as fast there):

| Work | CPU | A40, not compiled | factor |
|---|---|---|---|
| ordinary practice step, per researcher and problem | 16.3 ms | 0.156 ms (256 researchers x 16 problems) | 105 |
| practice at improving a researcher, per researcher | 2210 ms (8 problems) | 59.6 ms (64 researchers x 8 problems in the edit) | 37 |

One researcher alone is slower on the GPU than on the CPU (0.21 s against 0.13 s): the gain comes only from running many side by side. Compiling gives another factor of 1.6 to 3 and costs about 75 s per shape once (disk cache).

**Data.** `pool.py` draws problems beforehand with the CPU code of `episodes.py`: practice 49,152, near 12,288, develop 12,288, unseen 24,576. The sealed `final` split cannot be built with it. `unseen` has not been read by any experiment yet. Problems whose 128 judging rows hold fewer than 32 different new ones never judge (1.3%, R000006/F19).

## Editing steps (2026-12-27 09:59 UTC)

An editing step (editor -> 16 practice steps of a recipient -> independent evaluation) was limited by the processor that launches the kernels, not by the GPU: 6.0 s for 16 editors and about 8 to 12 s for 64. Profile: recomputation switched on where one graph is alive at a time (hooks on 100000 stored tensors), minibatches read step by step. After switching recomputation to the final evaluation only, reading the minibatches of a chunk at once and compiling 8 steps per call: 3.6 s for 16 editors, the same gradient to the last digit. All compiled shapes share one code object, so PyTorch's limit of 8 variants silently left later shapes uncompiled; the limit is now 512.

## Is the card really busy? (measured 19:33 UTC, all own jobs paused for two minutes)

| Judging, written functions, reference path | Networks at once | Network updates per second |
|---|---|---|
| 3 layers, 32 wide | 256 | 69,000 |
| | 512 | 105,000 |
| | 1024 | 110,000 |
| | 2048 | 110,000 |
| 5 layers, 64 wide | 256 | 19,300 |
| | 512 | 19,300 |

From about 500 networks on, the card and not the launching of small kernels is the limit. One process alone makes 271 steps a second with 384 networks, four processes together 254, four under NVIDIA's MPS 303 (the same numbers bit by bit). MPS was not adopted: 19% is less than the risk that one stopped job takes others with it. CPU: 5 of 7.65 cores in use, no throttling. So several jobs at once keep the card full but do not make any of them faster; what remains is the order of the queue. Stopped for that reason: `why4`, `whyw1`, `whyvw`, `vwblind`, `comb_mature5`, `spendm2` (each answered by a better controlled run or of low value for the open questions).

