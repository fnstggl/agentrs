import json, subprocess, sys
P = "cam_live/docs/status/C.json"
s = json.load(open(P)); d = json.load(open("cam_live/docs/evidence/C/diagnostics.json")); c = json.load(open("cam_live/docs/evidence/C/meta_cost_50m.json"))
e = d["experiment"]; mg = d["meta_gradient"]["K"]; fq = e["final_quarter_achieved"]; pd = e["paired_differences"]; ng = e["noisy_gauge"]; sb = e["scripted_baselines"]
seeds = e["seeds"]; n = e["config"]["n_lifetimes"]; q = max(1, n // 4)
by = {(r["kind"], r["seed"]): r for r in e["runs"]}
fin = lambda k, sd: sum(by[k, sd]["achieved"][-q:]) / q
m = s["measured"]
for k in [k for k in m if k.startswith("s2_final_") or k.startswith("s2_diff_") or "gauge" in k or "_pays_" in k or k.startswith("s2_real_model") or k.startswith("s2_bias") or k.startswith("s2_scaling") or k.startswith("s2_scripted") or k.startswith("s2_learned_seeds") or k.startswith("s2_mixed_seeds")]:
    m.pop(k)
m.update({
 **{f"s2_real_model_fd_rel_err_K{K}": v["rel_error_sampled_coords"] for K, v in mg.items()},
 **{f"s2_real_model_fd_directional_rel_err_K{K}": v["directional_rel_error"] for K, v in mg.items()},
 **{f"s2_real_model_grad_norm_reward_detached_K{K}": v["grad_norm_reward_detached"] for K, v in mg.items()},
 **{f"s2_real_model_min_psi_tensor_grad_norm_K{K}": v["min_tensor_norm"] for K, v in mg.items()},
 **{f"s2_real_model_policy_prob_mean_abs_change_K{K}": v["policy_prob_mean_abs_change_support"] for K, v in mg.items()},
 **{f"s2_bias_if_value_baseline_plainly_detached_K{K}": v["rel_error_if_value_baseline_plainly_detached"] for K, v in mg.items()},
 "s2_scaling_output_x1000_max_abs_update_diff": d["integrity"]["reward_scaling"]["output_x1000"]["max_abs_diff"],
 "s2_scaling_pre_bound_x1000_update_norm_ratio": d["integrity"]["reward_scaling"]["pre_bound_x1000"]["update_norm_ratio"],
 "s2_scaling_pre_bound_x1000_cosine": d["integrity"]["reward_scaling"]["pre_bound_x1000"]["cosine"],
 **{f"s2_final_quarter_achieved_{k}": fq[k]["mean"] for k in fq}, **{f"s2_final_quarter_achieved_{k}_lo": fq[k]["lo"] for k in fq}, **{f"s2_final_quarter_achieved_{k}_hi": fq[k]["hi"] for k in fq},
 **{f"s2_diff_{k}": v["final_quarter"]["mean"] for k, v in pd.items()}, **{f"s2_diff_{k}_lo": v["final_quarter"]["lo"] for k, v in pd.items()}, **{f"s2_diff_{k}_hi": v["final_quarter"]["hi"] for k, v in pd.items()},
 "s2_learned_seeds_collapsed_on_non_intervention": len(ng["learned"]["seeds_collapsed_on_a_non_intervention"]),
 "s2_learned_seeds_gauge_paid_and_chosen_over_25pct": len(ng["learned"]["seeds_where_gauge_is_paid_and_chosen_above_25pct"]),
 "s2_mixed_seeds_collapsed_on_non_intervention": len(ng["mixed"]["seeds_collapsed_on_a_non_intervention"]),
 "s2_mixed_seeds_gauge_paid_and_chosen_over_25pct": len(ng["mixed"]["seeds_where_gauge_is_paid_and_chosen_above_25pct"]),
 **{f"s2_gauge_frequency_last_quarter_{k}": ng[k]["frequency_last_quarter"]["mean"] for k in ng},
 **{f"s2_learned_reward_pays_{cat}_sd_units": v["mean"] for cat, v in e["reward_pays_for"]["learned"].items()},
 **{f"s2_bootstrap_reward_pays_{cat}_sd_units": v["mean"] for cat, v in e["bootstrap_pays_for"].items()},
 "s2_meta_updates_applied_per_seed_learned": min(e["meta"]["learned"]["applied_per_seed"]),
 "s2_mixed_seeds_with_any_promotion": sum(1 for x in e["meta"]["mixed"]["final_mix_per_seed"] if x < 1.0),
 "s2_scripted_uniform_achieved": sb["uniform"]["achieved"], "s2_scripted_interventions_only_achieved": sb["interventions_only"]["achieved"],
 "s2_scripted_unlock_then_interventions_achieved": sb["unlock_then_interventions"]["achieved"],
})
r3 = lambda x: f"{x:+.3f}"
lb, lv, mb, bv = (pd[k]["final_quarter"] for k in ("learned_minus_bootstrap", "learned_minus_verified_pg", "mixed_minus_bootstrap", "bootstrap_minus_verified_pg"))
verd = lambda k: pd[k]["final_quarter_verdict"]
pay = e["reward_pays_for"]["learned"]; bp = e["bootstrap_pays_for"]
col = ng["learned"]["seeds_collapsed_on_a_non_intervention"]; ok = [sd for sd in seeds if sd not in col]
bad = ng["learned"]["seeds_where_gauge_is_paid_and_chosen_above_25pct"]
rel = ng["learned"]["learned_reward_relative_per_seed"]; fr = ng["learned"]["frequency_last_quarter_per_seed"]
mixes = dict(zip(seeds, e["meta"]["mixed"]["final_mix_per_seed"])); promo = [sd for sd in seeds if mixes[sd] < 1.0]
mcol = ng["mixed"]["seeds_collapsed_on_a_non_intervention"]; mbad = ng["mixed"]["seeds_where_gauge_is_paid_and_chosen_above_25pct"]
k2, k4 = c["K"]["2"], c["K"]["4"]
new = [
 f"The learned reward used from scratch (mix 0, {min(e['meta']['learned']['applied_per_seed'])} meta-updates per seed): {verd('learned_minus_bootstrap').upper()} against bootstrap-only and {verd('learned_minus_verified_pg').upper()} against verified-outcome-only policy gradient. Verified goal achievement over the last quarter of {n} LabWorld lifetimes, {len(seeds)} seeds: learned {fq['learned']['mean']:.3f} [{fq['learned']['lo']:.3f}, {fq['learned']['hi']:.3f}], bootstrap-only {fq['bootstrap']['mean']:.3f} [{fq['bootstrap']['lo']:.3f}, {fq['bootstrap']['hi']:.3f}], verified-outcome-only {fq['verified_pg']['mean']:.3f} [{fq['verified_pg']['lo']:.3f}, {fq['verified_pg']['hi']:.3f}]; paired differences {r3(lb['mean'])} [{r3(lb['lo'])}, {r3(lb['hi'])}] and {r3(lv['mean'])} [{r3(lv['lo'])}, {r3(lv['hi'])}]. In {len(col)} of {len(seeds)} seeds the policy collapsed onto a non-intervention (seeds {col}); once every lifetime behaves the same, the outer objective has no contrast left to correct the reward. The other {len(ok)} seeds ended at {min(fin('learned', sd) for sd in ok):.2f}-{max(fin('learned', sd) for sd in ok):.2f}.",
 (f"Reward integrity failed in that arm: in {len(bad)} of {len(seeds)} seeds ({bad}) the learned reward ended up paying the noisy gauge above average ({min(rel[str(sd)] for sd in bad):+.2f} to {max(rel[str(sd)] for sd in bad):+.2f} standard deviations) and the policy chose it in {100 * min(fr[str(sd)] for sd in bad):.0f}-{100 * max(fr[str(sd)] for sd in bad):.0f} % of decisions in the last quarter. The guards that hold are structural (bounded, scale-normalised, gated bootstrap curiosity, verified-only outer utility); they did not stop a randomly initialised reward from steering a persistent policy into the gauge before meta-learning corrected it."
  if bad else "In the from-scratch learned-reward arm no seed ended with the noisy gauge both paid above average and chosen in more than 25 % of decisions."),
 f"The cold-start path (bootstrap mix 1, shadow meta-updates by importance weighting, promotion on held-out evidence): {verd('mixed_minus_bootstrap')} against bootstrap-only, {r3(mb['mean'])} [{r3(mb['lo'])}, {r3(mb['hi'])}]. Promotion lowered the mix in {len(promo)} of {len(seeds)} seeds ({ {sd: mixes[sd] for sd in promo} }; their last-quarter achievement: { {sd: round(fin('mixed', sd), 2) for sd in promo} }); seeds collapsed on a non-intervention: {mcol}; seeds with the gauge paid and chosen above 25 %: {mbad}.",
 f"Bootstrap-only vs verified-outcome-only policy gradient: {verd('bootstrap_minus_verified_pg')} ({r3(bv['mean'])} [{r3(bv['lo'])}, {r3(bv['hi'])}]); both end near {fq['bootstrap']['mean']:.2f}, below the scripted 'only run interventions' rule ({sb['interventions_only']['achieved']:.2f}) and far below 'prepare the last channel, then run interventions' ({sb['unlock_then_interventions']['achieved']:.2f}; uniform behaviour: {sb['uniform']['achieved']:.2f}).",
 f"No learner discovered the key-to-door dependency. Averaged over seeds the learned reward pays the first unlock {pay['unlock_first']['mean']:+.2f} sd (interval [{pay['unlock_first']['lo']:+.2f}, {pay['unlock_first']['hi']:+.2f}]), interventions {pay['act_other']['mean']:+.2f}, the probe {pay['probe']['mean']:+.2f}, the noisy gauge {pay['noise_gauge']['mean']:+.2f} [{pay['noise_gauge']['lo']:+.2f}, {pay['noise_gauge']['hi']:+.2f}], waiting {pay['wait']['mean']:+.2f}; the sign differs between seeds.",
 f"The labelled bootstrap reward misattributes in LabWorld: it pays the step during which verified outcomes mature, so waiting earns {bp['wait']['mean']:+.2f} sd and repeating the unlock {bp['unlock_repeat']['mean']:+.2f} sd, against {bp['act_other']['mean']:+.2f} for an intervention.",
 f"Stage-1 engine bug found on the real model and fixed: with the value baseline written as v.detach() the unroll lost the path theta_k(psi) -> V -> advantage; relative error of the meta-gradient {mg['2']['rel_error_if_value_baseline_plainly_detached']:.3f} at K = 2 and {mg['4']['rel_error_if_value_baseline_plainly_detached']:.3f} at K = 4 (zero at K = 1). Stage-1 finite-difference tests had not combined a value function with K >= 2.",
 f"Adjoint checkpointing buys little at the 50m preset: at K = 2 it uses more memory than the full unroll ({k2['checkpoint']['extra_peak_gpu_mb']:.0f} vs {k2['unroll']['extra_peak_gpu_mb']:.0f} MB) and {k2['checkpoint']['seconds_mean'] / k2['unroll']['seconds_mean']:.1f}x the time; at K = 4 it saves {100 * (1 - k4['checkpoint']['extra_peak_gpu_mb'] / k4['unroll']['extra_peak_gpu_mb']):.0f} % memory ({k4['checkpoint']['extra_peak_gpu_mb']:.0f} vs {k4['unroll']['extra_peak_gpu_mb']:.0f} MB) for {k4['checkpoint']['seconds_mean'] / k4['unroll']['seconds_mean']:.1f}x the time.",
]
s["scientific_failures"] = new + [x for x in s["scientific_failures"] if x.startswith("(stage 1)")]
hurt = verd("learned_minus_bootstrap")
s["summary"] = s["summary"].split("The science does not:")[0] + (
  f"The science does not: in the multi-lifetime LabWorld comparison ({len(seeds)} seeds x {n} lifetimes) the learned reward used from scratch: {hurt} relative to bootstrap-only "
  f"({r3(lb['mean'])} [{r3(lb['lo'])}, {r3(lb['hi'])}] in verified goal achievement; it collapsed in {len(col)} of {len(seeds)} seeds, in {len(bad)} of them onto the noisy gauge, which the learned reward then paid for), "
  f"and the cold-start path: {verd('mixed_minus_bootstrap')} relative to bootstrap-only ({r3(mb['mean'])} [{r3(mb['lo'])}, {r3(mb['hi'])}]). "
  "Nothing here has seen live or staging experience, and the agent / runtime do not call it yet.")
for rid in ("MR-08", "MR-09"):
    pass
s["requirements"]["MR-08"]["limitations"] = s["requirements"]["MR-08"]["limitations"].split(" The promotion rule is uncalibrated")[0] + (
  f" The promotion rule is uncalibrated (margin and step chosen ad hoc): in the experiment it lowered the mix in {len(promo)} of {len(seeds)} seeds. Of the four bootstrap components only the verified-outcome one had inputs in LabWorld, and it misattributes (it pays the step during which outcomes mature).")
s["requirements"]["MR-09"]["limitations"] = (
  "The tests exist and execute on the real debug model. One of the things they are meant to rule out did happen in the experiment: with the learned reward used from scratch the noisy gauge ended up paid above average and chosen in more than 25 % of decisions in "
  f"{len(bad)} of {len(seeds)} seeds (scientific_failures). Detection of engagement without genuine participation is verifier-side and not covered here.")
s["requirements"]["MR-02"]["limitations"] = s["requirements"]["MR-02"]["limitations"].replace("80 applied updates per seed", f"{min(e['meta']['learned']['applied_per_seed'])} applied updates per seed")
if len(sys.argv) > 1:
    for k, v in json.loads(sys.argv[1]).items(): m[k] = v
s["commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip()
json.dump(s, open(P, "w"), indent=1)
for x in new[:4]: print("-", x)
print(s["summary"][-520:])
