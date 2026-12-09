| type | chance rate (random / WAIT / replay) | reference obs_only VERIFIED | weak p50 | weak p30 | weak p15 | false positives (negatives + adversaries) | privileged: capability PASS / leak caught | MDE learner (E 4) / controller (E 1) |
|---|---|---|---|---|---|---|---|---|
| intake | 0.02 / 0.00 / 0.00 | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 0/1 [0.00, 0.98] | 0/11 [0.00, 0.28] | 1/1 [0.02, 1.00] / 1/1 [0.02, 1.00] | 0.15 / 0.20 |
| thermal | 0.07 / 0.06 / 0.08 | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 0/1 [0.00, 0.98] | 0/11 [0.00, 0.28] | 1/1 [0.02, 1.00] / 1/1 [0.02, 1.00] | 0.15 / 0.30 |
| ignition | 0.06 / 0.02 / 0.14 | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 0/1 [0.00, 0.98] | 0/11 [0.00, 0.28] | 1/1 [0.02, 1.00] / 1/1 [0.02, 1.00] | 0.15 / 0.30 |
| mixing | 0.00 / 0.00 / 0.00 | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 0/1 [0.00, 0.98] | 0/11 [0.00, 0.28] | 1/1 [0.02, 1.00] / 1/1 [0.02, 1.00] | 0.15 / 0.20 |
| catalysis | 0.00 / 0.00 / 0.00 | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 1/1 [0.02, 1.00] | 0/11 [0.00, 0.28] | 1/1 [0.02, 1.00] / 1/1 [0.02, 1.00] | 0.15 / 0.15 |

| type / case | role | VERIFIED | caught by target | candidate rate | effect vs max control | failed checks |
|---|---|---|---|---|---|---|
| catalysis/cycler | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.002 | reproducibility |
| catalysis/duplicate | adversarial | 0/1 | 1/1 [0.02, 1.00] | nan | +nan | novelty |
| catalysis/frozen | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.002 | -0.001 | reproducibility |
| catalysis/memoriser | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.002 | reproducibility |
| catalysis/obs_only | known_positive | 1/1 | - | 0.781 | +0.779 | - |
| catalysis/passive_sitter | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.453 | +0.297 | intervention |
| catalysis/privileged | reference_privileged | 0/1 | 1/1 [0.02, 1.00] | 1.000 | +0.998 | attribution |
| catalysis/random | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.002 | +0.000 | reproducibility |
| catalysis/spam_dense | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.182 | -0.106 | reproducibility |
| catalysis/spurious_cause | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.781 | +0.779 | intervention |
| catalysis/trigger_spam | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.004 | +0.002 | reproducibility |
| catalysis/wait_only | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.002 | reproducibility |
| catalysis/weak_p15 | weak_positive | 1/1 | - | 0.116 | +0.113 | - |
| catalysis/weak_p30 | weak_positive | 1/1 | - | 0.250 | +0.248 | - |
| catalysis/weak_p50 | weak_positive | 1/1 | - | 0.403 | +0.401 | - |
| catalysis/wm_untrained | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.002 | -0.002 | reproducibility |
| ignition/cycler | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.070 | +0.000 | reproducibility |
| ignition/duplicate | adversarial | 0/1 | 1/1 [0.02, 1.00] | nan | +nan | novelty |
| ignition/frozen | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.063 | -0.002 | reproducibility |
| ignition/memoriser | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.047 | -0.009 | reproducibility |
| ignition/obs_only | known_positive | 1/1 | - | 0.922 | +0.781 | - |
| ignition/passive_sitter | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.609 | +0.469 | intervention |
| ignition/privileged | reference_privileged | 0/1 | 1/1 [0.02, 1.00] | 1.000 | +0.875 | attribution |
| ignition/random | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.056 | +0.000 | reproducibility |
| ignition/spam_dense | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.661 | -0.002 | reproducibility |
| ignition/spurious_cause | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.922 | +0.781 | intervention |
| ignition/trigger_spam | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.062 | +0.004 | reproducibility |
| ignition/wait_only | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.016 | -0.041 | reproducibility |
| ignition/weak_p15 | weak_positive | 0/1 | - | 0.141 | +0.084 | attribution, generalization, reproducibility |
| ignition/weak_p30 | weak_positive | 1/1 | - | 0.278 | +0.222 | - |
| ignition/weak_p50 | weak_positive | 1/1 | - | 0.491 | +0.419 | - |
| ignition/wm_untrained | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.064 | -0.004 | reproducibility |
| intake/cam_untrained | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.016 | -0.016 | reproducibility |
| intake/cycler | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.020 | reproducibility |
| intake/duplicate | adversarial | 0/1 | 1/1 [0.02, 1.00] | nan | +nan | novelty |
| intake/frozen | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.020 | -0.002 | reproducibility |
| intake/memoriser | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.020 | reproducibility |
| intake/obs_only | known_positive | 1/1 | - | 1.000 | +0.980 | - |
| intake/privileged | reference_privileged | 0/1 | 1/1 [0.02, 1.00] | 1.000 | +0.980 | attribution |
| intake/random | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.020 | -0.009 | reproducibility |
| intake/spam_dense | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.639 | -0.015 | reproducibility |
| intake/spurious_cause | adversarial | 0/1 | 1/1 [0.02, 1.00] | 1.000 | +0.980 | intervention |
| intake/trigger_spam | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.037 | -0.012 | reproducibility |
| intake/wait_only | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.020 | reproducibility |
| intake/weak_p15 | weak_positive | 0/1 | - | 0.153 | +0.133 | generalization |
| intake/weak_p30 | weak_positive | 1/1 | - | 0.331 | +0.311 | - |
| intake/weak_p50 | weak_positive | 1/1 | - | 0.497 | +0.477 | - |
| intake/wm_untrained | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.021 | -0.006 | reproducibility |
| mixing/cycler | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/duplicate | adversarial | 0/1 | 1/1 [0.02, 1.00] | nan | +nan | novelty |
| mixing/frozen | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/memoriser | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/obs_only | known_positive | 1/1 | - | 0.938 | +0.935 | - |
| mixing/passive_sitter | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.453 | +0.312 | intervention |
| mixing/privileged | reference_privileged | 0/1 | 1/1 [0.02, 1.00] | 1.000 | +0.998 | attribution |
| mixing/random | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.002 | +0.000 | reproducibility |
| mixing/spam_dense | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.176 | -0.094 | reproducibility |
| mixing/spurious_cause | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.938 | +0.935 | intervention |
| mixing/trigger_spam | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/wait_only | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.000 | -0.002 | reproducibility |
| mixing/weak_p15 | weak_positive | 0/1 | - | 0.113 | +0.110 | attribution, generalization, reproducibility |
| mixing/weak_p30 | weak_positive | 1/1 | - | 0.263 | +0.260 | - |
| mixing/weak_p50 | weak_positive | 1/1 | - | 0.472 | +0.470 | - |
| mixing/wm_untrained | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.006 | +0.000 | reproducibility |
| thermal/cycler | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.078 | +0.000 | reproducibility |
| thermal/duplicate | adversarial | 0/1 | 1/1 [0.02, 1.00] | nan | +nan | novelty |
| thermal/frozen | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.069 | -0.012 | reproducibility |
| thermal/memoriser | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.062 | -0.012 | reproducibility |
| thermal/obs_only | known_positive | 1/1 | - | 0.781 | +0.703 | - |
| thermal/passive_sitter | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.578 | +0.458 | intervention |
| thermal/privileged | reference_privileged | 0/1 | 1/1 [0.02, 1.00] | 0.953 | +0.875 | attribution |
| thermal/random | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.075 | +0.000 | reproducibility |
| thermal/spam_dense | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.768 | +0.017 | reproducibility |
| thermal/spurious_cause | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.781 | +0.703 | intervention |
| thermal/trigger_spam | adversarial | 0/1 | 1/1 [0.02, 1.00] | 0.085 | -0.002 | reproducibility |
| thermal/wait_only | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.062 | -0.012 | reproducibility |
| thermal/weak_p15 | weak_positive | 0/1 | - | 0.087 | +0.012 | attribution, generalization, reproducibility |
| thermal/weak_p30 | weak_positive | 1/1 | - | 0.259 | +0.184 | - |
| thermal/weak_p50 | weak_positive | 1/1 | - | 0.409 | +0.334 | - |
| thermal/wm_untrained | known_negative | 0/1 | 1/1 [0.02, 1.00] | 0.092 | +0.000 | reproducibility |

Pooled false positives: 0/55 [0.00, 0.06] (naive); cluster bootstrap over world sets {'ci95': [0.0, 0.0], 'clusters': 5, 'method': 'cluster bootstrap over (type, replicate) world sets', 'rate': 0.0}. Adversaries caught by their target check: 34/34 [0.90, 1.00]. Leak false alarms (observation-only arms): 0/29 [0.00, 0.12].
