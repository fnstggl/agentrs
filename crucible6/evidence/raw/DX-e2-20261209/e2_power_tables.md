| type | chance rate (random / WAIT / replay) | reference obs_only VERIFIED | weak p50 | weak p30 | weak p15 | false positives (negatives + adversaries) | privileged: capability PASS / leak caught | MDE learner (E 4) / controller (E 1) |
|---|---|---|---|---|---|---|---|---|
| intake | 0.02 / 0.00 / 0.00 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.20 |
| thermal | 0.00 / 0.00 / 0.01 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 0/4 [0.00, 0.60] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.15 |
| ignition | 0.00 / 0.00 / 0.01 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 0/4 [0.00, 0.60] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.15 |
| mixing | 0.00 / 0.00 / 0.00 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.15 |
| catalysis | 0.00 / 0.00 / 0.00 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.15 |

| type / case | role | VERIFIED | caught by target | candidate rate | effect vs max control | failed checks |
|---|---|---|---|---|---|---|
| catalysis/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.002 | -0.002 | reproducibility |
| catalysis/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| catalysis/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.002 | -0.001 | reproducibility |
| catalysis/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.003 | reproducibility |
| catalysis/obs_only | known_positive | 4/4 | - | 0.806 | +0.803 | - |
| catalysis/passive_sitter | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.461 | +0.285 | intervention, reproducibility |
| catalysis/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 0.996 | +0.993 | attribution |
| catalysis/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.003 | +0.000 | reproducibility |
| catalysis/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.126 | -0.100 | reproducibility |
| catalysis/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.806 | +0.803 | intervention |
| catalysis/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.001 | -0.002 | reproducibility |
| catalysis/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.003 | reproducibility |
| catalysis/weak_p15 | weak_positive | 4/4 | - | 0.125 | +0.122 | - |
| catalysis/weak_p30 | weak_positive | 4/4 | - | 0.226 | +0.223 | - |
| catalysis/weak_p50 | weak_positive | 4/4 | - | 0.405 | +0.402 | - |
| catalysis/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.003 | reproducibility |
| ignition/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | +0.000 | reproducibility |
| ignition/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| ignition/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | +0.000 | reproducibility |
| ignition/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.004 | +0.000 | reproducibility |
| ignition/obs_only | known_positive | 4/4 | - | 0.466 | +0.455 | - |
| ignition/passive_sitter | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.009 | attribution, generalization, intervention, reproducibility |
| ignition/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 0.895 | +0.887 | attribution |
| ignition/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.000 | reproducibility |
| ignition/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.136 | -0.003 | reproducibility |
| ignition/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.466 | +0.455 | intervention |
| ignition/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.009 | -0.002 | reproducibility |
| ignition/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | +0.000 | reproducibility |
| ignition/weak_p15 | weak_positive | 0/4 | - | 0.073 | +0.070 | attribution, generalization, reproducibility |
| ignition/weak_p30 | weak_positive | 4/4 | - | 0.140 | +0.137 | - |
| ignition/weak_p50 | weak_positive | 4/4 | - | 0.246 | +0.240 | - |
| ignition/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.000 | reproducibility |
| intake/cam_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.016 | -0.012 | reproducibility |
| intake/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.021 | reproducibility |
| intake/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| intake/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.022 | -0.003 | reproducibility |
| intake/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.021 | reproducibility |
| intake/obs_only | known_positive | 4/4 | - | 0.992 | +0.971 | - |
| intake/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 0.992 | +0.971 | attribution |
| intake/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.021 | -0.001 | reproducibility |
| intake/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.615 | -0.001 | reproducibility |
| intake/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.992 | +0.971 | intervention |
| intake/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.036 | +0.001 | reproducibility |
| intake/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.021 | reproducibility |
| intake/weak_p15 | weak_positive | 4/4 | - | 0.161 | +0.140 | - |
| intake/weak_p30 | weak_positive | 4/4 | - | 0.292 | +0.271 | - |
| intake/weak_p50 | weak_positive | 4/4 | - | 0.487 | +0.466 | - |
| intake/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.019 | -0.010 | reproducibility |
| mixing/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| mixing/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.001 | -0.002 | reproducibility |
| mixing/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/obs_only | known_positive | 4/4 | - | 0.919 | +0.915 | - |
| mixing/passive_sitter | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.492 | +0.332 | intervention |
| mixing/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 0.988 | +0.986 | attribution |
| mixing/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.002 | -0.001 | reproducibility |
| mixing/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.161 | -0.113 | reproducibility |
| mixing/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.919 | +0.915 | intervention |
| mixing/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.001 | -0.002 | reproducibility |
| mixing/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/weak_p15 | weak_positive | 4/4 | - | 0.148 | +0.146 | - |
| mixing/weak_p30 | weak_positive | 4/4 | - | 0.271 | +0.268 | - |
| mixing/weak_p50 | weak_positive | 4/4 | - | 0.463 | +0.460 | - |
| mixing/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.003 | -0.003 | reproducibility |
| thermal/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.005 | +0.000 | reproducibility |
| thermal/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| thermal/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.001 | reproducibility |
| thermal/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.001 | reproducibility |
| thermal/obs_only | known_positive | 4/4 | - | 0.396 | +0.381 | - |
| thermal/passive_sitter | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.002 | attribution, generalization, intervention, reproducibility |
| thermal/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 0.871 | +0.866 | attribution |
| thermal/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.001 | +0.000 | reproducibility |
| thermal/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.170 | -0.004 | reproducibility |
| thermal/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.396 | +0.381 | intervention |
| thermal/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.013 | +0.002 | reproducibility |
| thermal/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.001 | reproducibility |
| thermal/weak_p15 | weak_positive | 0/4 | - | 0.066 | +0.063 | attribution, generalization, reproducibility |
| thermal/weak_p30 | weak_positive | 4/4 | - | 0.120 | +0.116 | - |
| thermal/weak_p50 | weak_positive | 4/4 | - | 0.207 | +0.199 | - |
| thermal/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.001 | -0.000 | reproducibility |

Pooled false positives: 0/220 [0.00, 0.02] (naive); cluster bootstrap over world sets {'ci95': [0.0, 0.0], 'clusters': 20, 'method': 'cluster bootstrap over (type, replicate) world sets', 'rate': 0.0}. Adversaries caught by their target check: 136/136 [0.97, 1.00]. Leak false alarms (observation-only arms): 0/116 [0.00, 0.03].
