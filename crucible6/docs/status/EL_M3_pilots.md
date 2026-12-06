# M3 learning pilots toward L3 (workstream EL, 2026-12-06)

Question (L3): do two or more learners acquire a useful communication protocol without supplied semantics?
These are **pilots on VALIDATION worlds only** (never evidence, no sealed set built or read). They size and shape
the proposed L3 registration (`docs/status/EL_L3_entry.json`).

## 1. Worlds: families on the v2-off base (D6-30) and a level ladder

* **Config module** `crucible6/scripts/m3_families.py` (versioned, `m3-families/v1`): `pilot_cfg(family, level)` =
  `gen.families.family_config(name, m2=V2_OFF, ...)`, where V2_OFF has every v2 layer off (bonds, push, excitation,
  ex_chem, marks, contact_conduction). `gen/families.py` is not edited.
* **Same world as the contract family.** For every family and level, the same seed generates identical v1 params and
  state fields under the v1-base and v2-off-base configs. Tested in
  `tests/test_m3_families.py::test_v2off_base_generates_the_same_world_as_the_v1_family`. Dynamics equal the v1 base
  for v1 action ids, up to L14 (the contract's current REACT rule).
* **Declared spaces (no masking).**
  * F1: n_actions 43 (29 + 14 v2 ids), obs grid 15x15x35, vec 102.
  * F2: n_actions 53 (39 + 14), grid 11x11x41, vec 114.
  * The 14 v2 ids fail with the layers off. The extra grid channels are always zero, and the extra vec entries are
    the last-action one-hot.
* **Ladder levels.** Selection is on generated, normally admitted worlds, by structural predicates read on the world
  side (as `crucible6/env/ladder.py`). Nothing reaches a learner but `env.observe` and the declared signal.
  * **L0**: L1-level-0 densities (deposit_fraction 0.35, deposit_max 24), and some option needs ONE species that is
    abundant (>= 2 cells within Chebyshev 4) near every agent at t = 0.
  * **L1**: the family's own densities, and some option needs one species.
  * **L2**: the family's default distribution.
  * The pilots use **L0** only (D6-25: start on the easiest levels).
* **Seed streams.** They are disjoint by construction (tested):
  * train: `5,000,000 + 1,000,000 * family + 100,000 * level + i`, top bit clear;
  * validation: `sha256("crucible6/m3/<family>/L<level>/validation/<i>")[:4] | 2**31`;
  * sealed: `sha256("crucible6/<experiment>/sealed/<salt>/<i>")[:4] | 2**31`, salt minted after training.

| family / level | config sha256 (prefix) | train pool (candidates tried) | validation pool (tried) |
|---|---|---|---|
| F1_scout_forager L0 | f66b7ee3489b1715 | 256 (704; 427 fail the predicate) | 64 (192) |
| F2_assay_novice L0 | d895cf5a16b46fbc | 256 (896; 635) | 64 (256) |

Full config JSON and hashes: `python crucible6/scripts/m3_families.py records`.
