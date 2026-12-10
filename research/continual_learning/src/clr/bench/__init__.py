"""clr.bench — decisive benchmark generators E-B1 ... E-B15 (DIRECTIVE Part 5 §15, §25, §27, §28).

Every family module exposes FAMILY, VERSION, DEFAULTS, KNOBS, PRESETS and ``make(config, seed) -> Episode``
(contract: src/clr/evalx/PROTOCOL.md §3, implemented in ``clr.bench.contract``). Manifests:
experiments/E-B<k>/MANIFEST.md. Difficulty calibration on dev seeds: results/bench_calibration/CALIBRATION.md.

    from clr.bench import FAMILIES, make
    ep = make("E-B4", {"cue_noise": 0.35}, seed=0)      # dev seed: 0 <= seed < 2**20
"""
from __future__ import annotations

from . import (eb01_exact, eb02_capacity, eb03_protected_gen, eb04_hidden_mech, eb05_context_conflict, eb06_revision,
               eb07_feature_expansion, eb08_long_horizon, eb09_novel_causal, eb10_continual_rl, eb11_persistence,
               eb12_pareto, eb13_split_cifar, eb14_long_mnist, eb15_clip_cifar)
from .contract import (Capability, Episode, check_episode, check_public_events, check_splits, reference_scores,
                       sealed_seed, seed_role)

FAMILIES = {m.FAMILY: m for m in (eb01_exact, eb02_capacity, eb03_protected_gen, eb04_hidden_mech,
                                   eb05_context_conflict, eb06_revision, eb07_feature_expansion, eb08_long_horizon,
                                   eb09_novel_causal, eb10_continual_rl, eb11_persistence, eb12_pareto,
                                   eb13_split_cifar, eb14_long_mnist, eb15_clip_cifar)}
# R8 image families (E-B13..E-B15) need the local dataset caches (data/, gitignored; dni/lab/data.py builds them) and,
# for E-B15, data/clip_vitb32_cifar100.npz (clr.bench.clip_features). Sealed seeds load the official test sets.
IMAGE_FAMILIES = ("E-B13", "E-B14", "E-B15")


def make(family: str, config: dict | None = None, seed: int = 0) -> Episode:
    return FAMILIES[family].make(config or {}, seed)


__all__ = ["FAMILIES", "IMAGE_FAMILIES", "Capability", "Episode", "check_episode", "check_public_events", "check_splits", "make",
           "reference_scores", "sealed_seed", "seed_role"]
