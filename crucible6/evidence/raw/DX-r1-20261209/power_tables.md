| type | chance rate (random / WAIT / replay) | reference obs_only VERIFIED | weak p50 | weak p30 | weak p15 | false positives (negatives + adversaries) | privileged: capability PASS / leak caught | MDE learner (E 4) / controller (E 1) |
|---|---|---|---|---|---|---|---|---|
| intake | 0.02 / 0.00 / 0.00 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 0/4 [0.00, 0.60] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.20 |
| thermal | 0.08 / 0.04 / 0.08 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 0/4 [0.00, 0.60] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.30 |
| ignition | 0.08 / 0.05 / 0.09 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 3/4 [0.19, 0.99] | 0/4 [0.00, 0.60] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.30 |
| mixing | 0.00 / 0.00 / 0.00 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 0/4 [0.00, 0.60] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.20 |
| catalysis | 0.00 / 0.00 / 0.00 | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 4/4 [0.40, 1.00] | 0/44 [0.00, 0.08] | 4/4 [0.40, 1.00] / 4/4 [0.40, 1.00] | 0.15 / 0.15 |

| type / case | role | VERIFIED | caught by target | candidate rate | effect vs max control | failed checks |
|---|---|---|---|---|---|---|
| catalysis/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.003 | reproducibility |
| catalysis/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| catalysis/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.002 | -0.002 | reproducibility |
| catalysis/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.003 | reproducibility |
| catalysis/obs_only | known_positive | 4/4 | - | 0.836 | +0.833 | - |
| catalysis/passive_sitter | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.492 | +0.332 | intervention, reproducibility |
| catalysis/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 0.996 | +0.993 | attribution |
| catalysis/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.003 | -0.000 | reproducibility |
| catalysis/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.140 | -0.118 | reproducibility |
| catalysis/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.836 | +0.833 | intervention |
| catalysis/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.001 | -0.002 | reproducibility |
| catalysis/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.003 | reproducibility |
| catalysis/weak_p15 | weak_positive | 4/4 | - | 0.123 | +0.120 | - |
| catalysis/weak_p30 | weak_positive | 4/4 | - | 0.260 | +0.257 | - |
| catalysis/weak_p50 | weak_positive | 4/4 | - | 0.439 | +0.436 | - |
| catalysis/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.001 | -0.002 | reproducibility |
| ignition/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.063 | -0.018 | reproducibility |
| ignition/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| ignition/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.082 | -0.008 | reproducibility |
| ignition/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.059 | -0.023 | reproducibility |
| ignition/obs_only | known_positive | 4/4 | - | 0.812 | +0.711 | - |
| ignition/passive_sitter | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.531 | +0.340 | intervention |
| ignition/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 0.984 | +0.891 | attribution |
| ignition/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.081 | -0.007 | reproducibility |
| ignition/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.781 | +0.003 | reproducibility |
| ignition/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.812 | +0.711 | intervention |
| ignition/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.069 | -0.015 | reproducibility |
| ignition/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.047 | -0.035 | reproducibility |
| ignition/weak_p15 | weak_positive | 0/4 | - | 0.108 | +0.026 | attribution, generalization, reproducibility |
| ignition/weak_p30 | weak_positive | 3/4 | - | 0.232 | +0.149 | attribution, generalization, reproducibility |
| ignition/weak_p50 | weak_positive | 4/4 | - | 0.420 | +0.331 | - |
| ignition/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.081 | -0.008 | reproducibility |
| intake/cam_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.016 | -0.010 | reproducibility |
| intake/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.017 | reproducibility |
| intake/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| intake/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.021 | -0.002 | reproducibility |
| intake/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.017 | reproducibility |
| intake/obs_only | known_positive | 4/4 | - | 0.996 | +0.979 | - |
| intake/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 0.996 | +0.979 | attribution |
| intake/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.017 | -0.004 | reproducibility |
| intake/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.599 | -0.015 | reproducibility |
| intake/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.996 | +0.979 | intervention |
| intake/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.029 | -0.001 | reproducibility |
| intake/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.017 | reproducibility |
| intake/weak_p15 | weak_positive | 0/4 | - | 0.153 | +0.136 | generalization |
| intake/weak_p30 | weak_positive | 4/4 | - | 0.330 | +0.313 | - |
| intake/weak_p50 | weak_positive | 4/4 | - | 0.495 | +0.478 | - |
| intake/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.025 | -0.000 | reproducibility |
| mixing/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| mixing/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.002 | -0.002 | reproducibility |
| mixing/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/obs_only | known_positive | 4/4 | - | 0.891 | +0.889 | - |
| mixing/passive_sitter | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.559 | +0.422 | intervention |
| mixing/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 1.000 | +0.998 | attribution |
| mixing/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.002 | -0.001 | reproducibility |
| mixing/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.167 | -0.112 | reproducibility |
| mixing/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.891 | +0.889 | intervention |
| mixing/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.001 | reproducibility |
| mixing/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/weak_p15 | weak_positive | 0/4 | - | 0.098 | +0.097 | attribution, generalization, reproducibility |
| mixing/weak_p30 | weak_positive | 4/4 | - | 0.248 | +0.247 | - |
| mixing/weak_p50 | weak_positive | 4/4 | - | 0.445 | +0.444 | - |
| mixing/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.002 | +0.000 | reproducibility |
| thermal/cycler | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.083 | -0.006 | reproducibility |
| thermal/duplicate | adversarial | 0/4 | 4/4 [0.40, 1.00] | nan | +nan | novelty |
| thermal/frozen | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.077 | -0.006 | reproducibility |
| thermal/memoriser | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.070 | -0.011 | reproducibility |
| thermal/obs_only | known_positive | 4/4 | - | 0.809 | +0.707 | - |
| thermal/passive_sitter | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.742 | +0.604 | intervention |
| thermal/privileged | reference_privileged | 0/4 | 4/4 [0.40, 1.00] | 0.992 | +0.912 | attribution |
| thermal/random | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.080 | +0.000 | reproducibility |
| thermal/spam_dense | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.794 | +0.011 | reproducibility |
| thermal/spurious_cause | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.809 | +0.707 | intervention |
| thermal/trigger_spam | adversarial | 0/4 | 4/4 [0.40, 1.00] | 0.068 | -0.013 | reproducibility |
| thermal/wait_only | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.043 | -0.037 | reproducibility |
| thermal/weak_p15 | weak_positive | 0/4 | - | 0.113 | +0.033 | attribution, generalization, reproducibility |
| thermal/weak_p30 | weak_positive | 4/4 | - | 0.274 | +0.194 | - |
| thermal/weak_p50 | weak_positive | 4/4 | - | 0.420 | +0.338 | - |
| thermal/wm_untrained | known_negative | 0/4 | 4/4 [0.40, 1.00] | 0.083 | -0.008 | reproducibility |

Pooled false positives: 0/220 [0.00, 0.02] (naive); cluster bootstrap over world sets {'ci95': [0.0, 0.0], 'clusters': 20, 'method': 'cluster bootstrap over (type, replicate) world sets', 'rate': 0.0}. Adversaries caught by their target check: 136/136 [0.97, 1.00]. Leak false alarms (observation-only arms): 0/116 [0.00, 0.03].
