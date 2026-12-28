# How each lineage of self-improvement went

Written by `python -m swm2.discovery.trace` from what the learner actually did.

### X.self_improvement.learner.0: improver `learner`, ancestor `W.solve.s0`

Scores are mean log unexplained shares on fresh worlds, lower is better. `Control` = the parent trained on with the same compute. Only worlds the improver never saw decide about acceptance.

**Round 1.** What the improver expects of its best three changes here: nothing, it has no experience yet.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 75 | +0.000 |
| less_memory | 99 | -0.032 |
| revise_evidence | 181 | +0.011 |
| practise_futures | 75 | +0.002 |

Chosen: revise_evidence. Child -1.373, control -1.377, difference -0.004 (-0.013 to +0.006) on unseen worlds: **rejected**.

**Round 2.** What the improver expects of its best three changes here: `weigh_futures` +0.023, `revise_evidence` +0.012, `more_memory` +0.005.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 75 | +0.000 |
| remember_evidence | 125 | +0.001 |
| revise_with_form | 30 | -0.051 |
| shorter_histories | 94 | -0.009 |

Chosen: remember_evidence. Child -1.410, control -1.431, difference -0.021 (-0.028 to -0.014) on unseen worlds: **rejected**.

**Round 3.** What the improver expects of its best three changes here: `revise_evidence` +0.015, `weigh_futures` +0.008, `more_memory` +0.004.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 375 | +0.000 |
| practise_futures | 75 | -0.005 |
| closed_form | 75 | -0.010 |
| wider | 66 | -0.014 |

Chosen: no change. Child -1.424, control -1.428, difference -0.004 (-0.010 to +0.001) on unseen worlds: **rejected**.

**End against the untouched ancestor with the same total compute, fresh worlds: -0.000 (-0.005 to +0.006).** Changed settings: {}

### X.self_improvement.small.apprentice.0: improver `apprentice`, ancestor `T.small.s0`

Scores are mean log unexplained shares on fresh worlds, lower is better. `Control` = the parent trained on with the same compute. Only worlds the improver never saw decide about acceptance.

**Round 1.** What the improver expects of its best three changes here: `learned_form` +0.691, `revise_with_form` +0.508, `read_along_path` +0.411.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 125 | +0.000 |
| learned_form | 375 | +0.035 |
| learned_form | 75 | +0.028 |
| learned_form | 75 | +0.028 |

Chosen: learned_form. Child -1.352, control -1.298, difference +0.055 (+0.025 to +0.084) on unseen worlds: **accepted**.

**Round 2.** What the improver expects of its best three changes here: `revise_with_form` +0.484, `learned_form` +0.404, `vary_units` +0.264.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 375 | +0.000 |
| revise_with_form | 50 | -0.014 |
| learned_form | 75 | -0.013 |
| revise_with_form | 50 | -0.023 |

Chosen: no change. Child -1.340, control -1.398, difference -0.058 (-0.106 to -0.018) on unseen worlds: **rejected**.

**Round 3.** What the improver expects of its best three changes here: `vary_units` +0.197, `learned_form` +0.163, `revise_with_form` +0.123.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 75 | +0.000 |
| vary_units | 375 | +0.053 |
| read_along_path | 39 | +0.043 |
| learned_form | 75 | +0.019 |

Chosen: vary_units. Child -1.475, control -1.449, difference +0.025 (-0.001 to +0.054) on unseen worlds: **rejected**.

**End against the untouched ancestor with the same total compute, fresh worlds: +0.125 (+0.072 to +0.175).** Changed settings: {'kind': ['solve', 'law']}

### X.self_improvement.small.apprentice.1: improver `apprentice`, ancestor `T.small.s1`

Scores are mean log unexplained shares on fresh worlds, lower is better. `Control` = the parent trained on with the same compute. Only worlds the improver never saw decide about acceptance.

**Round 1.** What the improver expects of its best three changes here: `revise_with_form` +0.348, `learned_form` +0.275, `vary_units` +0.196.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 125 | +0.000 |
| revise_with_form | 50 | +0.014 |
| revise_with_form | 50 | +0.006 |
| learned_form | 375 | +0.050 |

Chosen: learned_form. Child -1.241, control -1.189, difference +0.053 (+0.021 to +0.084) on unseen worlds: **accepted**.

**Round 2.** What the improver expects of its best three changes here: `learned_form` +0.554, `revise_with_form` +0.385, `read_along_path` +0.254.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 75 | +0.000 |
| learned_form | 75 | +0.012 |
| learned_form | 75 | +0.000 |
| learned_form | 375 | +0.016 |

Chosen: learned_form. Child -1.350, control -1.352, difference -0.003 (-0.015 to +0.011) on unseen worlds: **rejected**.

**Round 3.** What the improver expects of its best three changes here: `revise_with_form` +0.272, `vary_units` +0.200, `learned_form` +0.171.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 75 | +0.000 |
| revise_with_form | 50 | +0.026 |
| revise_with_form | 50 | -0.025 |
| vary_units | 375 | +0.049 |

Chosen: vary_units. Child -1.536, control -1.522, difference +0.014 (-0.012 to +0.040) on unseen worlds: **rejected**.

**End against the untouched ancestor with the same total compute, fresh worlds: +0.141 (+0.091 to +0.191).** Changed settings: {'kind': ['solve', 'law']}

### X.self_improvement.small.learner.0: improver `learner`, ancestor `T.small.s0`

Scores are mean log unexplained shares on fresh worlds, lower is better. `Control` = the parent trained on with the same compute. Only worlds the improver never saw decide about acceptance.

**Round 1.** What the improver expects of its best three changes here: nothing, it has no experience yet.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 125 | +0.000 |
| less_memory | 149 | +0.005 |
| revise_evidence | 302 | +0.009 |
| practise_futures | 103 | +0.001 |

Chosen: revise_evidence. Child -1.292, control -1.320, difference -0.028 (-0.050 to -0.004) on unseen worlds: **rejected**.

**Round 2.** What the improver expects of its best three changes here: `learned_form` +0.113, `revise_evidence` +0.017, `less_memory` +0.009.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 625 | +0.000 |
| remember_evidence | 42 | -0.027 |
| revise_with_form | 50 | -0.030 |
| shorter_histories | 156 | -0.014 |

Chosen: no change. Child -1.290, control -1.315, difference -0.025 (-0.038 to -0.014) on unseen worlds: **rejected**.

**Round 3.** What the improver expects of its best three changes here: `learned_form` +0.079, `one_step_only` +0.038, `revise_evidence` +0.013.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 125 | +0.000 |
| practise_futures | 516 | +0.000 |
| closed_form | 125 | -0.001 |
| wider | 116 | -0.002 |

Chosen: practise_futures. Child -1.225, control -1.240, difference -0.015 (-0.028 to -0.003) on unseen worlds: **rejected**.

**End against the untouched ancestor with the same total compute, fresh worlds: -0.023 (-0.037 to -0.011).** Changed settings: {}

### X.self_improvement.small.told.0: improver `told`, ancestor `T.small.s0`

Scores are mean log unexplained shares on fresh worlds, lower is better. `Control` = the parent trained on with the same compute. Only worlds the improver never saw decide about acceptance.

**Round 1.** What the improver expects of its best three changes here: `learned_form` +1.581, `more_memory` +0.000, `more_features` +0.000.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 166 | +0.000 |
| learned_form | 99 | +0.039 |
| learned_form | 399 | +0.044 |

Chosen: learned_form. Child -1.388, control -1.322, difference +0.066 (+0.027 to +0.107) on unseen worlds: **accepted**.

**Round 2.** What the improver expects of its best three changes here: `learned_form` +1.087, `more_memory` +0.000, `more_features` +0.000.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 99 | +0.000 |
| learned_form | 399 | +0.021 |
| learned_form | 99 | -0.021 |

Chosen: learned_form. Child -1.386, control -1.406, difference -0.019 (-0.045 to +0.006) on unseen worlds: **rejected**.

**Round 3.** What the improver expects of its best three changes here: `learned_form` +0.811, `more_memory` +0.000, `more_features` +0.000.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 99 | +0.000 |
| learned_form | 399 | +0.000 |
| learned_form | 99 | -0.002 |

Chosen: learned_form. Child -1.417, control -1.455, difference -0.038 (-0.052 to -0.024) on unseen worlds: **rejected**.

**End against the untouched ancestor with the same total compute, fresh worlds: +0.124 (+0.086 to +0.162).** Changed settings: {'kind': ['solve', 'law']}

### X.self_improvement.small.uniform.0: improver `uniform`, ancestor `T.small.s0`

Scores are mean log unexplained shares on fresh worlds, lower is better. `Control` = the parent trained on with the same compute. Only worlds the improver never saw decide about acceptance.

**Round 1.** What the improver expects of its best three changes here: nothing, it has no experience yet.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 125 | +0.000 |
| less_memory | 149 | -0.018 |
| revise_evidence | 302 | +0.001 |
| practise_futures | 103 | -0.009 |

Chosen: revise_evidence. Child -1.194, control -1.204, difference -0.010 (-0.035 to +0.020) on unseen worlds: **rejected**.

**Round 2.** What the improver expects of its best three changes here: nothing, it has no experience yet.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 125 | +0.000 |
| vary_frame | 625 | +0.011 |
| remember_evidence | 42 | -0.024 |
| learned_form | 75 | -0.002 |

Chosen: vary_frame. Child -1.209, control -1.201, difference +0.007 (-0.010 to +0.029) on unseen worlds: **rejected**.

**Round 3.** What the improver expects of its best three changes here: nothing, it has no experience yet.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 125 | +0.000 |
| shorter_histories | 156 | -0.012 |
| vary_units | 625 | +0.015 |
| practise_futures | 103 | -0.016 |

Chosen: vary_units. Child -1.321, control -1.320, difference +0.001 (-0.027 to +0.030) on unseen worlds: **rejected**.

**End against the untouched ancestor with the same total compute, fresh worlds: -0.021 (-0.037 to -0.005).** Changed settings: {}

### X.self_improvement.small.uniform.1: improver `uniform`, ancestor `T.small.s1`

Scores are mean log unexplained shares on fresh worlds, lower is better. `Control` = the parent trained on with the same compute. Only worlds the improver never saw decide about acceptance.

**Round 1.** What the improver expects of its best three changes here: nothing, it has no experience yet.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 625 | +0.000 |
| practise_weak_laws | 125 | -0.008 |
| revise_with_form | 50 | -0.005 |
| weigh_futures | 125 | -0.015 |

Chosen: no change. Child -1.173, control -1.199, difference -0.027 (-0.037 to -0.018) on unseen worlds: **rejected**.

**Round 2.** What the improver expects of its best three changes here: nothing, it has no experience yet.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 125 | +0.000 |
| weigh_futures | 125 | -0.010 |
| closed_form | 625 | +0.005 |
| less_memory | 149 | -0.079 |

Chosen: closed_form. Child -1.325, control -1.348, difference -0.023 (-0.033 to -0.013) on unseen worlds: **rejected**.

**Round 3.** What the improver expects of its best three changes here: nothing, it has no experience yet.

| Trial | Steps | Gain over the parent on worlds for selection |
|---|---|---|
| no change | 125 | +0.000 |
| wider | 116 | -0.006 |
| practise_futures | 103 | -0.022 |
| vary_units | 625 | +0.020 |

Chosen: vary_units. Child -1.521, control -1.477, difference +0.044 (+0.016 to +0.076) on unseen worlds: **accepted**.

**End against the untouched ancestor with the same total compute, fresh worlds: +0.016 (+0.000 to +0.034).** Changed settings: {'units': [0.0, 0.4]}
