# Experiments on binding unknown inputs to learned operations

All results are exploratory. Each stream has its own hidden maps, histories and targets. All means weight streams equally. Lower held-out negative log likelihood in nats is better. Improvements are control minus candidate. Intervals are descriptive paired 95% t intervals over streams. Multiple comparisons are unadjusted. CPU seconds cover simulation, training, scoring and competing arms inside the experiment timer. They omit development trials, process launch and external work.

## binding

12 independent streams. 72.95 CPU seconds across reported arms.

Costs for all training variants and preparation together 8.28 CPU seconds. Arm times below exclude fit. Accuracy and pair recovery use 8 observations. The fresh component averages over assignments of cell labels. All target pairs were held out from practice.

### transfer

| Arm | 0 | 1 | 2 | 4 | 8 | 16 | 32 | Acc at 8 | Pair at 8 | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | 1.3863 | 1.3803 | 1.3745 | 1.3588 | 1.3018 | 0.9428 | 0.4611 | 0.3833 | 0.2523 | 0.57 |
| 4 | 1.3863 | 1.3771 | 1.3659 | 1.3161 | 1.0435 | 0.7002 | 0.4343 | 0.5645 | 0.5339 | 2.12 |
| 16 | 1.3863 | 1.3690 | 1.3465 | 1.1488 | 0.2411 | 0.1131 | 0.1115 | 0.9402 | 0.9557 | 2.12 |
| 64 | 1.3863 | 1.3686 | 1.3456 | 1.1337 | 0.2259 | 0.1003 | 0.0983 | 0.9427 | 0.9557 | 2.09 |
| 128 | 1.3863 | 1.3685 | 1.3453 | 1.1309 | 0.2233 | 0.0988 | 0.0958 | 0.9391 | 0.9609 | 2.04 |
| shuffled | 1.3863 | 1.3819 | 1.3772 | 1.3654 | 1.3289 | 1.0123 | 0.4659 | 0.3687 | 0.2188 | 2.10 |
| forced | 1.3863 | 1.3666 | 1.3397 | 1.0637 | 0.1715 | 0.0983 | 0.0958 | 0.9465 | 0.9635 | 1.99 |
| true_old | 1.3863 | 1.3682 | 1.3444 | 1.1166 | 0.2166 | 0.0878 | 0.0853 | 0.9396 | 0.9635 | 2.10 |
| active | 1.3863 | 1.3654 | 1.3407 | 1.1331 | 0.3273 | 0.0977 | 0.0958 | 0.8747 | 0.9714 | 4.78 |
| yoked | 1.3863 | 1.3654 | 1.3407 | 1.1406 | 0.2517 | 0.0971 | 0.0958 | 0.9190 | 0.9297 | 6.69 |
| fresh_active | 1.3863 | 1.3803 | 1.3730 | 1.3552 | 1.2531 | 0.9367 | 0.4724 | 0.3612 | 0.7007 | 1.23 |
| erase | 1.3863 | 1.3685 | 1.3453 | 1.3863 | 1.1309 | 0.1106 | 0.0958 | 0.4989 | 0.2695 | 2.20 |
| rebuild | 1.3863 | 1.3685 | 1.3453 | 1.1309 | 0.2233 | 0.0988 | 0.0958 | 0.9391 | 0.9609 | 2.15 |

Paired reduction in loss at 8 observations

- 128 over fresh +1.0785 [+1.0422, +1.1147]
- 128 over 16 +0.0178 [+0.0077, +0.0280]
- 128 over shuffled +1.1056 [+1.0678, +1.1435]
- 128 over erase +0.9076 [+0.8684, +0.9468]
- active over 128 -0.1040 [-0.1555, -0.0525]
- active over yoked -0.0755 [-0.1059, -0.0452]

### replaced

| Arm | 0 | 1 | 2 | 4 | 8 | 16 | 32 | Acc at 8 | Pair at 8 | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fresh | 1.3863 | 1.3813 | 1.3727 | 1.3571 | 1.2905 | 0.9181 | 0.4713 | 0.3920 | 0.3115 | 0.59 |
| 4 | 1.3863 | 1.3830 | 1.3787 | 1.3757 | 1.3781 | 0.9741 | 0.4713 | 0.3455 | 0.2109 | 2.10 |
| 16 | 1.3863 | 1.3859 | 1.3841 | 1.4332 | 1.4047 | 0.9253 | 0.4713 | 0.3581 | 0.2500 | 2.00 |
| 64 | 1.3863 | 1.3865 | 1.3856 | 1.4496 | 1.4018 | 0.9227 | 0.4713 | 0.3625 | 0.2682 | 2.01 |
| 128 | 1.3863 | 1.3866 | 1.3858 | 1.4524 | 1.4022 | 0.9229 | 0.4713 | 0.3618 | 0.2656 | 2.01 |
| shuffled | 1.3863 | 1.3822 | 1.3761 | 1.3651 | 1.3215 | 0.9946 | 0.4779 | 0.3804 | 0.2995 | 2.09 |
| forced | 1.3863 | 1.3949 | 1.4093 | 1.7092 | 2.2134 | 2.4281 | 2.5907 | 0.2874 | 0.0964 | 2.12 |
| true_old | 1.3863 | 1.3872 | 1.3874 | 1.4757 | 1.3787 | 0.9202 | 0.4713 | 0.3705 | 0.2721 | 1.99 |
| active | 1.3863 | 1.3843 | 1.3859 | 1.4496 | 1.3652 | 0.9049 | 0.4843 | 0.3651 | 0.6536 | 4.95 |
| yoked | 1.3863 | 1.3843 | 1.3859 | 1.4407 | 1.3712 | 0.9086 | 0.4793 | 0.3722 | 0.4688 | 7.07 |
| fresh_active | 1.3863 | 1.3813 | 1.3744 | 1.3532 | 1.2383 | 0.9025 | 0.4840 | 0.3712 | 0.7183 | 1.19 |
| erase | 1.3863 | 1.3866 | 1.3858 | 1.3863 | 1.4524 | 1.1905 | 0.5361 | 0.2932 | 0.0781 | 2.15 |
| rebuild | 1.3863 | 1.3866 | 1.3858 | 1.4524 | 1.4022 | 0.9229 | 0.4713 | 0.3618 | 0.2656 | 2.18 |

Paired reduction in loss at 8 observations

- 128 over fresh -0.1117 [-0.1387, -0.0847]
- 128 over 16 +0.0025 [-0.0123, +0.0172]
- 128 over shuffled -0.0807 [-0.1071, -0.0543]
- 128 over erase +0.0502 [+0.0247, +0.0756]
- active over 128 +0.0370 [+0.0014, +0.0726]
- active over yoked +0.0060 [-0.0458, +0.0578]

## decision

8 independent streams. 58.71 CPU seconds across reported arms.

Costs for all training variants and preparation together 2.20 CPU seconds. Arm times below exclude fit. Accuracy and pair recovery use 8 observations. The fresh component averages over assignments of cell labels. All target pairs were held out from practice.

### transfer

| Arm | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Acc at 8 | Pair at 8 | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 1.3863 | 1.3714 | 1.3426 | 1.2802 | 1.1261 | 0.8034 | 0.4921 | 0.3170 | 0.2307 | 0.9326 | · | 1.20 |
| input | 1.3863 | 1.3631 | 1.3386 | 1.2762 | 1.1252 | 0.8171 | 0.5451 | 0.4163 | 0.3227 | 0.8874 | · | 2.39 |
| entropy | 1.3863 | 1.3699 | 1.3437 | 1.2843 | 1.1176 | 0.6584 | 0.2781 | 0.2007 | 0.1489 | 0.9769 | · | 2.10 |
| answer | 1.3863 | 1.3427 | 1.3046 | 1.2252 | 1.0278 | 0.6556 | 0.3016 | 0.1984 | 0.1637 | 0.9654 | · | 9.42 |
| wrong | 1.3863 | 1.3427 | 1.3046 | 1.2333 | 1.0736 | 0.7995 | 0.5409 | 0.3582 | 0.2786 | 0.9042 | · | 10.64 |
| no_transfer | 1.3863 | 1.3689 | 1.3553 | 1.3424 | 1.3212 | 1.2939 | 1.2682 | 1.2186 | 1.1663 | 0.4546 | · | 2.46 |

Paired reduction in loss at 8 observations

- answer over input +0.1590 [+0.1101, +0.2080]
- answer over random +0.0670 [+0.0378, +0.0962]
- answer over entropy -0.0148 [-0.0671, +0.0375]
- answer over wrong +0.1149 [+0.0526, +0.1772]
- entropy over random +0.0818 [+0.0377, +0.1259]
- answer over no_transfer +1.0026 [+0.9556, +1.0496]

### replaced

| Arm | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Acc at 8 | Pair at 8 | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random | 1.3863 | 1.3847 | 1.3830 | 1.3983 | 1.4563 | 1.5411 | 1.5321 | 1.4471 | 1.3902 | 0.3604 | · | 1.11 |
| input | 1.3863 | 1.3853 | 1.3855 | 1.3988 | 1.4483 | 1.5151 | 1.4703 | 1.4309 | 1.3497 | 0.3679 | · | 2.39 |
| entropy | 1.3863 | 1.3843 | 1.3914 | 1.4044 | 1.4627 | 1.5955 | 1.5437 | 1.4294 | 1.4120 | 0.3582 | · | 1.95 |
| answer | 1.3863 | 1.3783 | 1.3773 | 1.3951 | 1.4578 | 1.5349 | 1.5053 | 1.3849 | 1.2803 | 0.4072 | · | 9.38 |
| wrong | 1.3863 | 1.3783 | 1.3773 | 1.3935 | 1.4436 | 1.5061 | 1.5153 | 1.4273 | 1.3701 | 0.3828 | · | 10.96 |
| no_transfer | 1.3863 | 1.3712 | 1.3546 | 1.3382 | 1.3222 | 1.2938 | 1.2553 | 1.2119 | 1.1520 | 0.4644 | · | 2.52 |

Paired reduction in loss at 8 observations

- answer over input +0.0694 [-0.0274, +0.1662]
- answer over random +0.1099 [+0.0388, +0.1810]
- answer over entropy +0.1317 [+0.0625, +0.2008]
- answer over wrong +0.0898 [+0.0153, +0.1644]
- entropy over random -0.0218 [-0.0828, +0.0393]
- answer over no_transfer -0.1283 [-0.1672, -0.0894]

## continual

8 independent streams. 40.60 CPU seconds across reported arms.

Each evaluation gets eight replies. Early means first eight tasks of a regime and late means last sixteen. The learner receives no change markers. The storage budget grows. All alternatives use the same underlying proposals as applicable.

| Regime | Fresh | First map | Latest map | Flat archive | Online | Online gain over flat |
|---|---:|---:|---:|---:|---:|---:|
| A_early | 1.2758 | 1.2758 | 1.2758 | 1.2758 | 1.2758 | +0.0000 [+0.0000, +0.0000] |
| A_late | 1.2897 | 0.2278 | 0.2096 | 0.2157 | 0.1915 | +0.0242 [+0.0051, +0.0433] |
| A_all | 1.2869 | 0.6474 | 0.6407 | 0.6429 | 0.6291 | +0.0138 [+0.0045, +0.0230] |
| B_early | 1.2847 | 1.3900 | 1.3396 | 1.3646 | 1.3212 | +0.0434 [-0.0208, +0.1075] |
| B_late | 1.3013 | 1.3938 | 0.2382 | 0.3122 | 0.2231 | +0.0892 [+0.0466, +0.1317] |
| B_all | 1.2925 | 1.3996 | 0.7092 | 0.7731 | 0.6797 | +0.0933 [+0.0710, +0.1157] |
| return_A_early | 1.2862 | 0.2235 | 1.3429 | 0.2781 | 0.2024 | +0.0756 [+0.0454, +0.1058] |
| return_A_late | 1.2907 | 0.2460 | 0.3927 | 0.2945 | 0.2131 | +0.0814 [+0.0494, +0.1133] |
| return_A_all | 1.2882 | 0.2311 | 0.9117 | 0.2920 | 0.2006 | +0.0914 [+0.0665, +0.1164] |
| C_early | 1.2995 | 1.4502 | 1.4470 | 1.4102 | 1.3978 | +0.0124 [-0.0284, +0.0532] |
| C_late | 1.2932 | 1.3920 | 0.1887 | 0.3051 | 0.1681 | +0.1370 [+0.1128, +0.1613] |
| C_all | 1.2958 | 1.4094 | 0.6474 | 0.7472 | 0.6029 | +0.1444 [+0.1254, +0.1634] |
| independent_early | 1.3039 | 1.4289 | 1.4279 | 1.4182 | 1.3530 | +0.0652 [-0.0282, +0.1587] |
| independent_late | 1.3001 | 1.4349 | 1.3588 | 1.4374 | 1.3116 | +0.1259 [+0.0691, +0.1826] |
| independent_all | 1.3073 | 1.4408 | 1.3950 | 1.4364 | 1.3263 | +0.1100 [+0.0585, +0.1615] |

## abstraction

12 independent streams. 45.50 CPU seconds across reported arms.

Exact match of the discovered partition to the true one, allowing transposition and arbitrary group names. 4 → 0/12, 16 → 11/12, 64 → 12/12, shuffled → 0/12.

Costs for all training variants and preparation together 29.83 CPU seconds. Arm times below exclude fit. Accuracy and pair recovery use 16 observations. The fresh component averages over assignments of cell labels. All target pairs were held out from practice.

### new_readout

| Arm | 0 | 1 | 2 | 4 | 8 | 16 | 32 | Acc at 16 | Pair at 16 | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scratch | 1.3863 | 1.3708 | 1.3581 | 1.3323 | 1.2707 | 0.9305 | 0.4709 | 0.5930 | · | 0.56 |
| oracle | 1.3863 | 1.3577 | 1.3389 | 1.2880 | 0.9925 | 0.2915 | 0.1209 | 0.8792 | · | 0.62 |
| 4 | 1.3863 | 1.3708 | 1.3581 | 1.3323 | 1.2707 | 0.9305 | 0.4709 | 0.5930 | · | 0.60 |
| 16 | 1.3863 | 1.3576 | 1.3386 | 1.2879 | 0.9958 | 0.2947 | 0.1227 | 0.8774 | · | 0.61 |
| 64 | 1.3863 | 1.3577 | 1.3389 | 1.2880 | 0.9925 | 0.2915 | 0.1209 | 0.8792 | · | 0.58 |
| shuffled | 1.3863 | 1.3700 | 1.3570 | 1.3311 | 1.2710 | 0.9556 | 0.5146 | 0.5858 | · | 0.57 |
| permuted | 1.3863 | 1.3634 | 1.3507 | 1.3347 | 1.5328 | 1.9279 | 1.9651 | 0.4300 | · | 0.54 |
| hedge | 1.3863 | 1.3611 | 1.3429 | 1.2978 | 1.0507 | 0.3273 | 0.1211 | 0.8707 | · | 1.44 |
| template | 1.3863 | 1.3677 | 1.3533 | 1.3244 | 1.2658 | 0.9972 | 0.4925 | 0.5898 | · | 2.42 |

Paired reduction in loss at 16 observations

- 64 over scratch +0.6390 [+0.6126, +0.6654]
- 64 over template +0.7057 [+0.6737, +0.7377]
- 64 over 16 +0.0032 [-0.0038, +0.0103]
- 64 over shuffled +0.6641 [+0.6253, +0.7030]
- 64 over permuted +1.6364 [+1.5404, +1.7325]
- hedge over scratch +0.6032 [+0.5740, +0.6324]

### new_partition

| Arm | 0 | 1 | 2 | 4 | 8 | 16 | 32 | Acc at 16 | Pair at 16 | CPU s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| scratch | 1.3863 | 1.3740 | 1.3612 | 1.3334 | 1.2720 | 0.9469 | 0.4824 | 0.5913 | · | 0.53 |
| oracle | 1.3863 | 1.3716 | 1.3569 | 1.3313 | 1.5363 | 1.8668 | 1.9136 | 0.4357 | · | 0.74 |
| 4 | 1.3863 | 1.3740 | 1.3612 | 1.3334 | 1.2720 | 0.9469 | 0.4824 | 0.5913 | · | 0.55 |
| 16 | 1.3863 | 1.3715 | 1.3568 | 1.3311 | 1.5329 | 1.8683 | 1.9034 | 0.4358 | · | 0.54 |
| 64 | 1.3863 | 1.3716 | 1.3569 | 1.3313 | 1.5363 | 1.8668 | 1.9136 | 0.4357 | · | 0.56 |
| shuffled | 1.3863 | 1.3735 | 1.3603 | 1.3322 | 1.2727 | 0.9623 | 0.5270 | 0.5876 | · | 0.56 |
| permuted | 1.3863 | 1.3700 | 1.3544 | 1.3280 | 1.5370 | 1.8201 | 1.8577 | 0.4447 | · | 0.56 |
| hedge | 1.3863 | 1.3699 | 1.3532 | 1.3199 | 1.2946 | 0.9744 | 0.4914 | 0.5858 | · | 1.35 |
| template | 1.3863 | 1.3728 | 1.3598 | 1.3319 | 1.2874 | 1.0258 | 0.4873 | 0.5545 | · | 2.32 |

Paired reduction in loss at 16 observations

- 64 over scratch -0.9198 [-0.9627, -0.8769]
- 64 over template -0.8410 [-0.8919, -0.7902]
- 64 over 16 +0.0015 [-0.0018, +0.0049]
- 64 over shuffled -0.9045 [-0.9514, -0.8575]
- 64 over permuted -0.0467 [-0.1244, +0.0310]
- hedge over scratch -0.0274 [-0.0396, -0.0153]
