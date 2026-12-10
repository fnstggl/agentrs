# I2 progress log (radical architect I2)

**Status:** complete for this brief.

Constraints honoured:
- Read only `dni/AGENT_PREAMBLE.md` plus this folder.
- CPU 103 only, one thread per process; no git operations.
- No LOG.jsonl writes: calling `record.py` would mean reading it, which this brief forbids. Every run is a JSON file
  under `results/` produced by the scripts named below.

## Files
- `PROPOSAL_I2.md`: Architecture A, the Clonal Recombination Library (CRL), and Architecture B, the Germinal-Centre
  Network (GCN). Also the synthesis of the borrowed literature.
- `RESULTS.md`: all numbers. `FAILED.md`: discarded ideas. `PROPOSED_REGISTRY_EDITS.md`: proposed
  hypothesis and failed-idea entries.
- Code:
  - `world.py`: latent-concept-DAG stream.
  - `crl.py`: Architecture A, boolean instance.
  - `baselines.py`: baselines.
  - `run_toy.py`: runs one cell.
  - `summarize.py`: aggregation.
  - `test_crl.py`: 3 invariant tests, passing.
- Sweeps:
  - `sweep_discovery.sh` → `results/disc/`. The coop and compart rows were run by hand with
    `--variants full --coop 1` and `--prior compart`.
  - `sweep_main.sh` → `results/main/`, `results/cond/`. I stopped this sweep by hand after `mlp_K128_s1`; see
    `results/main_sweep.log`.

## Timeline
1. CRL v0 (KT evidence) → v1 (deterministic-table evidence). Kept: main-all 0.866 → 0.880 over 3 seeds.
2. Tried re-entry, strict admission, coalition commits and the two-compartment prior. All neutral or negative in a
   single pass; see FAILED.md.
3. Main sweep, 5 worlds:
   - K=64: CRL 0.869 vs frozen-library + perfect memory 0.814 vs no library 0.754. Best conventional baseline is
     RF-ridge at 0.655.
   - K=128: 0.947 vs 0.851. K=32: no growth, so no gap.
   - Conditions at K=64: no hidden concepts 0.932; 2 passes 0.924; scrambled order 0.841.
4. MLP hyper-parameter check: the default is not under-tuned (config A is worse). Config B was skipped: over budget.
5. CPU 103 was shared with two processes from `dni/teams/G` during the last phase. This is flagged in
   PROPOSED_REGISTRY_EDITS.md.

## If resuming
The next experiment is PROPOSAL B-E1 / A-E5: a perceptual compositional stream against frozen-CLIP + k-NN with
perfect memory. Before that, the cheapest high-value fix to test is **dependent re-binding** for the error cascade
(I2-H3): when a parent is superseded, offer each open child a re-fit onto the new parent.
