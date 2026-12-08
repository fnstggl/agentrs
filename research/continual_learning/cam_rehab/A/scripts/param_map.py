"""Map the research copy's module groups to CAM Live's ~86 M trainable parameters.

Live counts: audit/CAM_LIVE_AUDIT.md §1 (run-22 checkpoint MANIFEST). The live split of ExperientialCore into blocks vs
state/readout, and checks of the other counts, come from instantiating the copied CAM modules at the live dimensions
(d_model 768, 6 layers, 12 heads, d_ff 1024, 8 slots, F 128; configs/cam_live_lcl_2gpu.yaml as cited by the audit).
"""
from __future__ import annotations

import os

import expkit  # noqa: F401
from expkit import RESULTS, atomic_json

import torch

from camlive_c8db8c48a.nn.core import ExperientialCore
from camlive_c8db8c48a.nn.decision import DecisionTrunk, FeatureMap
from camlive_c8db8c48a.nn.fast import FastPrior
from camlive_c8db8c48a.predict.lc import CandidateAttention, GoalValueHead, OutcomeHead
from camlive_c8db8c48a.predict.world import LatentTransition

from camrehab.envs import RAW_DIMS
from camrehab.model import CamResearchModel, ModelConfig

AUDIT = {  # audit §1 table (live run-22 checkpoint)
    "ExperientialCore": 36_615_656, "ExperienceTokenizer (incl. frozen sem_proj 5.01 M)": 6_033_218,
    "DecisionTrunk": 4_720_128, "FeatureMap": 3_343_104, "Action/Goal/Query encoders": 621_312 + 590_592 + 765_696,
    "lcl_attend (CandidateAttention)": 2_362_368, "FastPrior": 33_539, "lcl_value": 790_278, "lcl_intent": 790_278,
    "lcl_verified": 198_657, "predict_world": 1_022_954, "predict_transition": 1_977_600,
    "predict_evaluator": 783_192, "predict_policy": 702_339, "predict_consequence": 286_975,
    "predict_content": 284_448, "predict_downstream": 84_195, "credit_cocoa": 925_696, "credit_rudder": 559_361,
    "LoRA (semantic_adapters)": 13_893_632, "LatentBridge (semantic_adapters)": 7_276_672, "R_psi (reward)": 949_121,
    "total persistent trainable (MANIFEST)": 85_611_011}


def n(m) -> int:
    return sum(p.numel() for p in m.parameters())


def main():
    torch.manual_seed(0)
    core = ExperientialCore(768, 6, 12, 1024, 8)
    state_names = CamResearchModel.CORE_STATE
    core_state = sum(p.numel() for k, p in core.named_parameters() if k.split(".")[0] in state_names)
    live_inst = {"ExperientialCore": n(core), "core_blocks (blocks + final_norm)": n(core) - core_state,
                 "core_state (slots, write / gate, readout)": core_state,
                 "DecisionTrunk(768, 768)": n(DecisionTrunk(768, 768)), "FeatureMap(768, 384, 128)": n(FeatureMap(768, 384, 128)),
                 "CandidateAttention(768)": n(CandidateAttention(768)), "FastPrior(128)": n(FastPrior(128)),
                 "GoalValueHead(768, 256, 3)": n(GoalValueHead(768, 256, 3)), "OutcomeHead(768, 1, 256)": n(OutcomeHead(768, 1, 256)),
                 "LatentTransition(768, 256, 3)": n(LatentTransition(768, hidden=256, n_members=3))}
    del core
    rm = CamResearchModel(ModelConfig(), RAW_DIMS).count()
    tok_live = AUDIT["ExperienceTokenizer (incl. frozen sem_proj 5.01 M)"] - 5_013_888
    rows = [
        ("tokenizer", "ExperienceTokenizer trainable channels (sem_proj 12288x384+384x768 frozen <-> FrozenProxy)", tok_live),
        ("core_blocks", "ExperientialCore blocks (time-biased self-attention, slot cross-attention, SwiGLU)", live_inst["core_blocks (blocks + final_norm)"]),
        ("core_state", "ExperientialCore slots / gated write / readout", live_inst["core_state (slots, write / gate, readout)"]),
        ("encoders", "Action / Goal / Query encoders", AUDIT["Action/Goal/Query encoders"]),
        ("trunk", "DecisionTrunk", AUDIT["DecisionTrunk"]),
        ("feature_map", "FeatureMap", AUDIT["FeatureMap"]),
        ("lcl_attend", "CandidateAttention", AUDIT["lcl_attend (CandidateAttention)"]),
        ("fast_prior", "FastPrior", AUDIT["FastPrior"]),
        ("lcl_value", "lcl_value GoalValueHead", AUDIT["lcl_value"]),
        ("lcl_verified", "lcl_verified OutcomeHead", AUDIT["lcl_verified"]),
        ("world", "predict_world (WorldHeads; research: Gaussian OutcomeHead)", AUDIT["predict_world"]),
        ("transition", "predict_transition (LatentTransition)", AUDIT["predict_transition"]),
    ]
    table = [{"group": g, "live_module": desc, "live_params": lp, "research_params": rm.get(g, 0)} for g, desc, lp in rows]
    modelled = sum(r["live_params"] for r in table)
    not_modelled = {k: AUDIT[k] for k in ("lcl_intent", "predict_evaluator", "predict_policy", "predict_consequence",
                                          "predict_content", "predict_downstream", "credit_cocoa", "credit_rudder",
                                          "LoRA (semantic_adapters)", "LatentBridge (semantic_adapters)", "R_psi (reward)")}
    out = {"table": table, "live_modelled_total": modelled, "live_not_modelled": not_modelled,
           "live_not_modelled_total": sum(not_modelled.values()),
           "check_sum_vs_manifest": modelled + sum(not_modelled.values()) + 5_013_888,
           "manifest_total": AUDIT["total persistent trainable (MANIFEST)"], "live_instantiated": live_inst,
           "audit_counts": AUDIT, "research_counts": rm}
    atomic_json(os.path.join(RESULTS, "param_map.json"), out)
    for r in table:
        print(f"{r['group']:13s} live {r['live_params']:>12,d}  research {r['research_params']:>8,d}  {r['live_module']}")
    print("modelled", f"{modelled:,d}", "not modelled", f"{out['live_not_modelled_total']:,d}", "sum+sem_proj",
          f"{out['check_sum_vs_manifest']:,d}", "manifest", f"{out['manifest_total']:,d}")
    print(live_inst)


if __name__ == "__main__":
    main()
