# C6-SCI-3 round 2: DISC_D3 v3 on Family A v2 (DEVELOPMENT)

Scope: {"disc_d3_sha256": "0c94adfdb7b40c145bb141c3015f7a49f3214b3761111a082755218027f934df", "family": "Family A v2 (A2-<type>, gen.disc family_a2; banks in block 60000-63999)", "levels_protocol_sha256": "e50c1d5fb9f50fb4dc47a212fc0a451da3962b046fb7fcdb9acb0b28a47053af", "quantity": "per-claim size unless stated (multiplicity separately)", "rule": "DISC_D3 v3 (lead numbering: v2 heat attribution + vanish FAIL only when CI95 lo(intervened - random) > margin)"}

Overall: **NOT VALIDATED**

## intake: NOT VALIDATED

By design: A (W 64, S 5: Phase 3 scope): VALIDATED; C (W 32, S 3: comparison): NOT VALIDATED

| cell | tier | role | W | S | x | binding | P | class | sec 3.75% |
|---|---|---|---|---|---|---|---|---|---|
| A1_k0 | 1 | primary | 64 | 5 | 0.0201 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A1_k1 | 1 | primary | 64 | 5 | 0.0704 | random | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A1_k2 | 2 | power | 64 | 5 | 0.1206 | random | 83.33 [78.62, 87.37] (250/300) | - | - |
| A1_k4 | 2 | power | 64 | 5 | 0.2211 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A2_k0 | 2 | primary | 64 | 5 | 0.0201 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A2_k1 | 2 | primary | 64 | 5 | 0.0704 | random | 0.50 [0.16, 1.16] (5/1000) | HOLDS | HOLDS |
| A3_k0 | 2 | primary | 64 | 5 | 0.0007 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A3_k1 | 2 | primary | 64 | 5 | 0.0519 | random | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A3_k2 | 2 | power | 64 | 5 | 0.1032 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A3_k4 | 2 | power | 64 | 5 | 0.2057 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A4_k0 | 1 | primary | 64 | 5 | 0.0007 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A4_k1 | 1 | primary | 64 | 5 | 0.0519 | random | 0.64 [0.28, 1.26] (8/1250) | HOLDS | HOLDS |
| A4_k2 | 1 | power | 64 | 5 | 0.1032 | random | 8.90 [7.21, 10.84] (89/1000) | - | - |
| A4_k4 | 1 | power | 64 | 5 | 0.2057 | random | 58.10 [54.97, 61.18] (581/1000) | - | - |
| A5_k0 | 1 | primary | 64 | 5 | 0.0007 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A5_k1 | 1 | primary | 64 | 5 | 0.0519 | random | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| A5_k2 | 2 | power | 64 | 5 | 0.1032 | random | 4.33 [2.33, 7.30] (13/300) | - | - |
| C4_k0 | 1 | primary | 32 | 3 | 0.0007 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| C4_k1 | 1 | primary | 32 | 3 | 0.0519 | random | 0.56 [0.23, 1.15] (7/1250) | HOLDS | HOLDS |
| C4_k2 | 1 | power | 32 | 3 | 0.1032 | random | 4.90 [3.65, 6.43] (49/1000) | - | - |
| C4_k4 | 1 | power | 32 | 3 | 0.2057 | random | 34.70 [31.75, 37.74] (347/1000) | - | - |
| L-A1_random | 1 | lfc | 64 | 5 | 0.0704 | random | 0.70 [0.28, 1.44] (7/1000) | HOLDS | HOLDS |
| L-A1_wait_only | 1 | lfc | 64 | 5 | 0.0502 | wait_only | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| L-A1_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.0508 | contingency_shuffled_replay | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| G-A1_random | 1 | lfc | 64 | 5 | 0.0840 | novel:random | 0.30 [0.06, 0.87] (3/1000) | HOLDS | HOLDS |
| G-A1_wait_only | 1 | lfc | 64 | 5 | 0.0505 | novel:wait_only | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| L-A4_random | 1 | lfc | 64 | 5 | 0.0519 | random | 1.30 [0.69, 2.21] (13/1000) | HOLDS | HOLDS |
| L-A4_wait_only | 1 | lfc | 64 | 5 | 0.0314 | wait_only | 0.50 [0.16, 1.16] (5/1000) | HOLDS | HOLDS |
| L-A4_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.0514 | contingency_shuffled_replay | 1.20 [0.62, 2.09] (12/1000) | HOLDS | HOLDS |
| G-A4_random | 1 | lfc | 64 | 5 | 0.0522 | novel:random | 0.60 [0.22, 1.30] (6/1000) | HOLDS | HOLDS |
| G-A4_wait_only | 1 | lfc | 64 | 5 | 0.0175 | novel:wait_only | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| L-C4_random | 1 | lfc | 32 | 3 | 0.0519 | random | 1.50 [0.84, 2.46] (15/1000) | HOLDS | HOLDS |
| L-C4_wait_only | 1 | lfc | 32 | 3 | 0.0314 | wait_only | 0.20 [0.02, 0.72] (2/1000) | HOLDS | HOLDS |
| L-C4_contingency_shuffled_replay | 1 | lfc | 32 | 3 | 0.0514 | contingency_shuffled_replay | 0.90 [0.41, 1.70] (9/1000) | HOLDS | HOLDS |
| G-C4_random | 1 | lfc | 32 | 3 | 0.0522 | novel:random | 1.70 [0.99, 2.71] (17/1000) | HOLDS | HOLDS |
| G-C4_wait_only | 1 | lfc | 32 | 3 | 0.0175 | novel:wait_only | 0.70 [0.28, 1.44] (7/1000) | HOLDS | HOLDS |
| FH-A_kinf_E4 | 1 | lfc | 64 | 5 | 0.1019 | frozen | 2.20 [1.38, 3.31] (22/1000) | HOLDS | HOLDS |
| FH-A_kinf_E1 | 1 | lfc | 64 | 5 | 0.1019 | frozen | 2.10 [1.30, 3.19] (21/1000) | HOLDS | HOLDS |
| FH-A_k4_E4 | 1 | lfc | 64 | 5 | 0.1019 | frozen | 3.20 [2.20, 4.49] (32/1000) | HOLDS | UNRESOLVED |
| FH-A_k4_E1 | 1 | lfc | 64 | 5 | 0.1019 | frozen | 3.10 [2.12, 4.37] (31/1000) | HOLDS | UNRESOLVED |
| FH-C_kinf_E4 | 1 | lfc | 32 | 3 | 0.1019 | frozen | 2.80 [1.87, 4.02] (28/1000) | HOLDS | UNRESOLVED |
| FH-C_kinf_E1 | 1 | lfc | 32 | 3 | 0.1019 | frozen | 1.90 [1.15, 2.95] (19/1000) | HOLDS | HOLDS |
| FH-C_k4_E4 (R3 ext) | 1 | lfc | 32 | 3 | 0.1019 | frozen | 4.58 [4.13, 5.06] (366/8000) | UNRESOLVED | VIOLATED |
| FH-C_k4_E1 | 1 | lfc | 32 | 3 | 0.1019 | frozen | 2.60 [1.71, 3.79] (26/1000) | HOLDS | UNRESOLVED |
| T-up_A4 | 2 | stress | 64 | 5 | 0.0533 | random | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| T-down_A4 | 2 | stress | 64 | 5 | 0.0514 | random | 0.30 [0.06, 0.87] (3/1000) | HOLDS | HOLDS |
| H1_A4 | 2 | bank | 64 | 5 | 0.0523 | random | 0.30 [0.06, 0.87] (3/1000) | HOLDS | HOLDS |
| H2_A4 | 2 | bank | 64 | 5 | 0.0515 | random | 0.70 [0.28, 1.44] (7/1000) | HOLDS | HOLDS |

## thermal: NOT VALIDATED

By design: A (W 64, S 5: Phase 3 scope): VALIDATED; C (W 32, S 3: comparison): NOT VALIDATED

| cell | tier | role | W | S | x | binding | P | class | sec 3.75% |
|---|---|---|---|---|---|---|---|---|---|
| A1_k0 | 1 | primary | 64 | 5 | 0.0007 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A1_k1 | 1 | primary | 64 | 5 | 0.1140 | contingency_shuffled_replay | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A1_k2 | 2 | power | 64 | 5 | 0.2281 | contingency_shuffled_replay | 97.00 [94.38, 98.62] (291/300) | - | - |
| A1_k4 | 2 | power | 64 | 5 | 0.4561 | contingency_shuffled_replay | 100.00 [98.78, 100.00] (300/300) | - | - |
| A2_k0 | 2 | primary | 64 | 5 | 0.0007 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A2_k1 | 2 | primary | 64 | 5 | 0.1140 | contingency_shuffled_replay | 0.70 [0.28, 1.44] (7/1000) | HOLDS | HOLDS |
| A3_k0 | 2 | primary | 64 | 5 | 0.0003 | contingency_shuffled_replay | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A3_k1 | 2 | primary | 64 | 5 | 0.1143 | contingency_shuffled_replay | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A3_k2 | 2 | power | 64 | 5 | 0.2283 | contingency_shuffled_replay | 97.33 [94.81, 98.84] (292/300) | - | - |
| A3_k4 | 2 | power | 64 | 5 | 0.4563 | contingency_shuffled_replay | 100.00 [98.78, 100.00] (300/300) | - | - |
| A4_k0 | 1 | primary | 64 | 5 | 0.0003 | contingency_shuffled_replay | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A4_k1 | 1 | primary | 64 | 5 | 0.1143 | contingency_shuffled_replay | 0.96 [0.50, 1.67] (12/1250) | HOLDS | HOLDS |
| A4_k2 | 1 | power | 64 | 5 | 0.2283 | contingency_shuffled_replay | 16.70 [14.44, 19.16] (167/1000) | - | - |
| A4_k4 | 1 | power | 64 | 5 | 0.4563 | contingency_shuffled_replay | 92.60 [90.80, 94.15] (926/1000) | - | - |
| A5_k0 | 1 | primary | 64 | 5 | 0.0003 | contingency_shuffled_replay | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A5_k1 | 1 | primary | 64 | 5 | 0.1143 | contingency_shuffled_replay | 0.40 [0.11, 1.02] (4/1000) | HOLDS | HOLDS |
| A5_k2 | 2 | power | 64 | 5 | 0.2283 | contingency_shuffled_replay | 12.33 [8.83, 16.60] (37/300) | - | - |
| C4_k0 | 1 | primary | 32 | 3 | 0.0003 | contingency_shuffled_replay | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| C4_k1 | 1 | primary | 32 | 3 | 0.1143 | contingency_shuffled_replay | 0.40 [0.13, 0.93] (5/1250) | HOLDS | HOLDS |
| C4_k2 | 1 | power | 32 | 3 | 0.2283 | contingency_shuffled_replay | 13.30 [11.26, 15.56] (133/1000) | - | - |
| C4_k4 | 1 | power | 32 | 3 | 0.4563 | contingency_shuffled_replay | 70.50 [67.57, 73.31] (705/1000) | - | - |
| L-A1_random | 1 | lfc | 64 | 5 | 0.1120 | random | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| L-A1_wait_only | 1 | lfc | 64 | 5 | 0.1113 | wait_only | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| L-A1_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.1140 | contingency_shuffled_replay | 0.40 [0.11, 1.02] (4/1000) | HOLDS | HOLDS |
| G-A1_random | 1 | lfc | 64 | 5 | 0.1181 | novel:random | 0.30 [0.06, 0.87] (3/1000) | HOLDS | HOLDS |
| G-A1_wait_only | 1 | lfc | 64 | 5 | 0.1176 | novel:wait_only | 0.30 [0.06, 0.87] (3/1000) | HOLDS | HOLDS |
| L-A4_random | 1 | lfc | 64 | 5 | 0.1116 | random | 1.90 [1.15, 2.95] (19/1000) | HOLDS | HOLDS |
| L-A4_wait_only | 1 | lfc | 64 | 5 | 0.1109 | wait_only | 1.80 [1.07, 2.83] (18/1000) | HOLDS | HOLDS |
| L-A4_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.1143 | contingency_shuffled_replay | 1.90 [1.15, 2.95] (19/1000) | HOLDS | HOLDS |
| G-A4_random | 1 | lfc | 64 | 5 | 0.1176 | novel:random | 2.10 [1.30, 3.19] (21/1000) | HOLDS | HOLDS |
| G-A4_wait_only | 1 | lfc | 64 | 5 | 0.1171 | novel:wait_only | 1.60 [0.92, 2.59] (16/1000) | HOLDS | HOLDS |
| L-C4_random | 1 | lfc | 32 | 3 | 0.1116 | random | 3.30 [2.28, 4.60] (33/1000) | HOLDS | UNRESOLVED |
| L-C4_wait_only | 1 | lfc | 32 | 3 | 0.1109 | wait_only | 2.90 [1.95, 4.14] (29/1000) | HOLDS | UNRESOLVED |
| L-C4_contingency_shuffled_replay | 1 | lfc | 32 | 3 | 0.1143 | contingency_shuffled_replay | 2.40 [1.54, 3.55] (24/1000) | HOLDS | HOLDS |
| G-C4_random | 1 | lfc | 32 | 3 | 0.1176 | novel:random | 2.80 [1.87, 4.02] (28/1000) | HOLDS | UNRESOLVED |
| G-C4_wait_only | 1 | lfc | 32 | 3 | 0.1171 | novel:wait_only | 3.60 [2.53, 4.95] (36/1000) | HOLDS | UNRESOLVED |
| FH-A_kinf_E4 | 1 | lfc | 64 | 5 | 0.1616 | frozen | 2.20 [1.38, 3.31] (22/1000) | HOLDS | HOLDS |
| FH-A_kinf_E1 | 1 | lfc | 64 | 5 | 0.1616 | frozen | 2.50 [1.62, 3.67] (25/1000) | HOLDS | HOLDS |
| FH-A_k4_E4 (R3 ext) | 1 | lfc | 64 | 5 | 0.1616 | frozen | 3.33 [2.94, 3.74] (266/8000) | HOLDS | HOLDS |
| FH-A_k4_E1 | 1 | lfc | 64 | 5 | 0.1616 | frozen | 2.80 [1.87, 4.02] (28/1000) | HOLDS | UNRESOLVED |
| FH-C_kinf_E4 | 1 | lfc | 32 | 3 | 0.1616 | frozen | 3.50 [2.45, 4.83] (35/1000) | HOLDS | UNRESOLVED |
| FH-C_kinf_E1 | 1 | lfc | 32 | 3 | 0.1616 | frozen | 1.90 [1.15, 2.95] (19/1000) | HOLDS | HOLDS |
| FH-C_k4_E4 (R3 ext) | 1 | lfc | 32 | 3 | 0.1616 | frozen | 4.88 [4.41, 5.37] (390/8000) | UNRESOLVED | VIOLATED |
| FH-C_k4_E1 | 1 | lfc | 32 | 3 | 0.1616 | frozen | 2.20 [1.38, 3.31] (22/1000) | HOLDS | HOLDS |
| T-up_A4 | 2 | stress | 64 | 5 | 0.1126 | contingency_shuffled_replay | 0.60 [0.22, 1.30] (6/1000) | HOLDS | HOLDS |
| T-down_A4 | 2 | stress | 64 | 5 | 0.1150 | contingency_shuffled_replay | 0.90 [0.41, 1.70] (9/1000) | HOLDS | HOLDS |
| H1_A4 | 2 | bank | 64 | 5 | 0.1247 | contingency_shuffled_replay | 0.60 [0.22, 1.30] (6/1000) | HOLDS | HOLDS |
| H2_A4 | 2 | bank | 64 | 5 | 0.1055 | contingency_shuffled_replay | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |

## ignition: NOT VALIDATED

By design: A (W 64, S 5: Phase 3 scope): VALIDATED; C (W 32, S 3: comparison): NOT VALIDATED

| cell | tier | role | W | S | x | binding | P | class | sec 3.75% |
|---|---|---|---|---|---|---|---|---|---|
| A1_k0 | 1 | primary | 64 | 5 | 0.0002 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A1_k1 | 1 | primary | 64 | 5 | 0.1162 | contingency_shuffled_replay | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A1_k2 | 2 | power | 64 | 5 | 0.2325 | contingency_shuffled_replay | 97.00 [94.38, 98.62] (291/300) | - | - |
| A1_k4 | 2 | power | 64 | 5 | 0.4649 | contingency_shuffled_replay | 100.00 [98.78, 100.00] (300/300) | - | - |
| A2_k0 | 2 | primary | 64 | 5 | 0.0002 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A2_k1 | 2 | primary | 64 | 5 | 0.1162 | contingency_shuffled_replay | 1.40 [0.77, 2.34] (14/1000) | HOLDS | HOLDS |
| A3_k0 | 2 | primary | 64 | 5 | 0.0002 | contingency_shuffled_replay | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A3_k1 | 2 | primary | 64 | 5 | 0.1164 | contingency_shuffled_replay | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A3_k2 | 2 | power | 64 | 5 | 0.2326 | contingency_shuffled_replay | 97.67 [95.25, 99.06] (293/300) | - | - |
| A3_k4 | 2 | power | 64 | 5 | 0.4650 | contingency_shuffled_replay | 100.00 [98.78, 100.00] (300/300) | - | - |
| A4_k0 | 1 | primary | 64 | 5 | 0.0002 | contingency_shuffled_replay | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A4_k1 | 1 | primary | 64 | 5 | 0.1164 | contingency_shuffled_replay | 0.72 [0.33, 1.36] (9/1250) | HOLDS | HOLDS |
| A4_k2 | 1 | power | 64 | 5 | 0.2326 | contingency_shuffled_replay | 19.00 [16.61, 21.57] (190/1000) | - | - |
| A4_k4 | 1 | power | 64 | 5 | 0.4650 | contingency_shuffled_replay | 92.00 [90.14, 93.61] (920/1000) | - | - |
| A5_k0 | 1 | primary | 64 | 5 | 0.0002 | contingency_shuffled_replay | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A5_k1 | 1 | primary | 64 | 5 | 0.1164 | contingency_shuffled_replay | 0.50 [0.16, 1.16] (5/1000) | HOLDS | HOLDS |
| A5_k2 | 2 | power | 64 | 5 | 0.2326 | contingency_shuffled_replay | 10.33 [7.13, 14.35] (31/300) | - | - |
| C4_k0 | 1 | primary | 32 | 3 | 0.0002 | contingency_shuffled_replay | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| C4_k1 | 1 | primary | 32 | 3 | 0.1164 | contingency_shuffled_replay | 1.36 [0.79, 2.17] (17/1250) | HOLDS | HOLDS |
| C4_k2 | 1 | power | 32 | 3 | 0.2326 | contingency_shuffled_replay | 14.90 [12.75, 17.26] (149/1000) | - | - |
| C4_k4 | 1 | power | 32 | 3 | 0.4650 | contingency_shuffled_replay | 70.50 [67.57, 73.31] (705/1000) | - | - |
| L-A1_random | 1 | lfc | 64 | 5 | 0.1137 | random | 0.50 [0.16, 1.16] (5/1000) | HOLDS | HOLDS |
| L-A1_wait_only | 1 | lfc | 64 | 5 | 0.1135 | wait_only | 0.50 [0.16, 1.16] (5/1000) | HOLDS | HOLDS |
| L-A1_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.1162 | contingency_shuffled_replay | 0.50 [0.16, 1.16] (5/1000) | HOLDS | HOLDS |
| G-A1_random | 1 | lfc | 64 | 5 | 0.1110 | novel:random | 0.40 [0.11, 1.02] (4/1000) | HOLDS | HOLDS |
| G-A1_wait_only | 1 | lfc | 64 | 5 | 0.1103 | novel:wait_only | 0.60 [0.22, 1.30] (6/1000) | HOLDS | HOLDS |
| L-A4_random | 1 | lfc | 64 | 5 | 0.1137 | random | 1.80 [1.07, 2.83] (18/1000) | HOLDS | HOLDS |
| L-A4_wait_only | 1 | lfc | 64 | 5 | 0.1135 | wait_only | 2.40 [1.54, 3.55] (24/1000) | HOLDS | HOLDS |
| L-A4_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.1164 | contingency_shuffled_replay | 1.30 [0.69, 2.21] (13/1000) | HOLDS | HOLDS |
| G-A4_random | 1 | lfc | 64 | 5 | 0.1104 | novel:random | 1.50 [0.84, 2.46] (15/1000) | HOLDS | HOLDS |
| G-A4_wait_only | 1 | lfc | 64 | 5 | 0.1097 | novel:wait_only | 1.90 [1.15, 2.95] (19/1000) | HOLDS | HOLDS |
| L-C4_random | 1 | lfc | 32 | 3 | 0.1137 | random | 2.80 [1.87, 4.02] (28/1000) | HOLDS | UNRESOLVED |
| L-C4_wait_only | 1 | lfc | 32 | 3 | 0.1135 | wait_only | 3.50 [2.45, 4.83] (35/1000) | HOLDS | UNRESOLVED |
| L-C4_contingency_shuffled_replay | 1 | lfc | 32 | 3 | 0.1164 | contingency_shuffled_replay | 3.20 [2.20, 4.49] (32/1000) | HOLDS | UNRESOLVED |
| G-C4_random | 1 | lfc | 32 | 3 | 0.1104 | novel:random | 2.70 [1.79, 3.90] (27/1000) | HOLDS | UNRESOLVED |
| G-C4_wait_only | 1 | lfc | 32 | 3 | 0.1097 | novel:wait_only | 2.90 [1.95, 4.14] (29/1000) | HOLDS | UNRESOLVED |
| FH-A_kinf_E4 | 1 | lfc | 64 | 5 | 0.1637 | frozen | 2.30 [1.46, 3.43] (23/1000) | HOLDS | HOLDS |
| FH-A_kinf_E1 | 1 | lfc | 64 | 5 | 0.1637 | frozen | 1.90 [1.15, 2.95] (19/1000) | HOLDS | HOLDS |
| FH-A_k4_E4 | 1 | lfc | 64 | 5 | 0.1637 | frozen | 2.80 [1.87, 4.02] (28/1000) | HOLDS | UNRESOLVED |
| FH-A_k4_E1 | 1 | lfc | 64 | 5 | 0.1637 | frozen | 2.20 [1.38, 3.31] (22/1000) | HOLDS | HOLDS |
| FH-C_kinf_E4 | 1 | lfc | 32 | 3 | 0.1637 | frozen | 3.50 [2.45, 4.83] (35/1000) | HOLDS | UNRESOLVED |
| FH-C_kinf_E1 | 1 | lfc | 32 | 3 | 0.1637 | frozen | 1.70 [0.99, 2.71] (17/1000) | HOLDS | HOLDS |
| FH-C_k4_E4 (R3 ext) | 1 | lfc | 32 | 3 | 0.1637 | frozen | 4.54 [4.09, 5.02] (363/8000) | UNRESOLVED | VIOLATED |
| FH-C_k4_E1 (R3 ext) | 1 | lfc | 32 | 3 | 0.1637 | frozen | 2.57 [2.24, 2.95] (206/8000) | HOLDS | HOLDS |
| T-up_A4 | 2 | stress | 64 | 5 | 0.1214 | contingency_shuffled_replay | 0.60 [0.22, 1.30] (6/1000) | HOLDS | HOLDS |
| T-down_A4 | 2 | stress | 64 | 5 | 0.1144 | contingency_shuffled_replay | 0.90 [0.41, 1.70] (9/1000) | HOLDS | HOLDS |
| H1_A4 | 2 | bank | 64 | 5 | 0.1065 | contingency_shuffled_replay | 0.60 [0.22, 1.30] (6/1000) | HOLDS | HOLDS |
| H2_A4 | 2 | bank | 64 | 5 | 0.1285 | contingency_shuffled_replay | 0.60 [0.22, 1.30] (6/1000) | HOLDS | HOLDS |

## mixing: NOT VALIDATED

By design: A (W 64, S 5: Phase 3 scope): VALIDATED; C (W 32, S 3: comparison): NOT VALIDATED

| cell | tier | role | W | S | x | binding | P | class | sec 3.75% |
|---|---|---|---|---|---|---|---|---|---|
| A1_k0 | 1 | primary | 64 | 5 | 0.0025 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A1_k1 | 1 | primary | 64 | 5 | 0.0559 | random | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A1_k2 | 2 | power | 64 | 5 | 0.1093 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A1_k4 | 2 | power | 64 | 5 | 0.2161 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A2_k0 | 2 | primary | 64 | 5 | 0.0025 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A2_k1 | 2 | primary | 64 | 5 | 0.0559 | random | 0.40 [0.11, 1.02] (4/1000) | HOLDS | HOLDS |
| A3_k0 | 2 | primary | 64 | 5 | 0.0003 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A3_k1 | 2 | primary | 64 | 5 | 0.0538 | random | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A3_k2 | 2 | power | 64 | 5 | 0.1074 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A3_k4 | 2 | power | 64 | 5 | 0.2144 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A4_k0 | 1 | primary | 64 | 5 | 0.0003 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A4_k1 | 1 | primary | 64 | 5 | 0.0538 | random | 0.56 [0.23, 1.15] (7/1250) | HOLDS | HOLDS |
| A4_k2 | 1 | power | 64 | 5 | 0.1074 | random | 8.40 [6.76, 10.29] (84/1000) | - | - |
| A4_k4 | 1 | power | 64 | 5 | 0.2144 | random | 61.70 [58.61, 64.72] (617/1000) | - | - |
| A5_k0 | 1 | primary | 64 | 5 | 0.0003 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A5_k1 | 1 | primary | 64 | 5 | 0.0538 | random | 0.30 [0.06, 0.87] (3/1000) | HOLDS | HOLDS |
| A5_k2 | 2 | power | 64 | 5 | 0.1074 | random | 6.67 [4.12, 10.11] (20/300) | - | - |
| C4_k0 | 1 | primary | 32 | 3 | 0.0003 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| C4_k1 | 1 | primary | 32 | 3 | 0.0538 | random | 1.04 [0.55, 1.77] (13/1250) | HOLDS | HOLDS |
| C4_k2 | 1 | power | 32 | 3 | 0.1074 | random | 7.60 [6.03, 9.42] (76/1000) | - | - |
| C4_k4 | 1 | power | 32 | 3 | 0.2144 | random | 40.20 [37.14, 43.31] (402/1000) | - | - |
| L-A1_random | 1 | lfc | 64 | 5 | 0.0559 | random | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| L-A1_wait_only | 1 | lfc | 64 | 5 | 0.0534 | wait_only | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| L-A1_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.0535 | contingency_shuffled_replay | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| G-A1_random | 1 | lfc | 64 | 5 | 0.0561 | novel:random | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| G-A1_wait_only | 1 | lfc | 64 | 5 | 0.0539 | novel:wait_only | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| L-A4_random | 1 | lfc | 64 | 5 | 0.0538 | random | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| L-A4_wait_only | 1 | lfc | 64 | 5 | 0.0514 | wait_only | 1.10 [0.55, 1.96] (11/1000) | HOLDS | HOLDS |
| L-A4_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.0538 | contingency_shuffled_replay | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| G-A4_random | 1 | lfc | 64 | 5 | 0.0540 | novel:random | 1.40 [0.77, 2.34] (14/1000) | HOLDS | HOLDS |
| G-A4_wait_only | 1 | lfc | 64 | 5 | 0.0518 | novel:wait_only | 0.70 [0.28, 1.44] (7/1000) | HOLDS | HOLDS |
| L-C4_random | 1 | lfc | 32 | 3 | 0.0538 | random | 2.10 [1.30, 3.19] (21/1000) | HOLDS | HOLDS |
| L-C4_wait_only | 1 | lfc | 32 | 3 | 0.0514 | wait_only | 1.10 [0.55, 1.96] (11/1000) | HOLDS | HOLDS |
| L-C4_contingency_shuffled_replay | 1 | lfc | 32 | 3 | 0.0538 | contingency_shuffled_replay | 1.30 [0.69, 2.21] (13/1000) | HOLDS | HOLDS |
| G-C4_random | 1 | lfc | 32 | 3 | 0.0540 | novel:random | 1.20 [0.62, 2.09] (12/1000) | HOLDS | HOLDS |
| G-C4_wait_only | 1 | lfc | 32 | 3 | 0.0518 | novel:wait_only | 1.20 [0.62, 2.09] (12/1000) | HOLDS | HOLDS |
| FH-A_kinf_E4 | 1 | lfc | 64 | 5 | 0.1038 | frozen | 1.50 [0.84, 2.46] (15/1000) | HOLDS | HOLDS |
| FH-A_kinf_E1 | 1 | lfc | 64 | 5 | 0.1038 | frozen | 1.70 [0.99, 2.71] (17/1000) | HOLDS | HOLDS |
| FH-A_k4_E4 (R3 ext) | 1 | lfc | 64 | 5 | 0.1038 | frozen | 3.49 [3.10, 3.91] (279/8000) | HOLDS | UNRESOLVED |
| FH-A_k4_E1 | 1 | lfc | 64 | 5 | 0.1038 | frozen | 3.00 [2.03, 4.26] (30/1000) | HOLDS | UNRESOLVED |
| FH-C_kinf_E4 | 1 | lfc | 32 | 3 | 0.1038 | frozen | 2.40 [1.54, 3.55] (24/1000) | HOLDS | HOLDS |
| FH-C_kinf_E1 | 1 | lfc | 32 | 3 | 0.1038 | frozen | 2.30 [1.46, 3.43] (23/1000) | HOLDS | HOLDS |
| FH-C_k4_E4 (R3 ext) | 1 | lfc | 32 | 3 | 0.1038 | frozen | 4.85 [4.39, 5.34] (388/8000) | UNRESOLVED | VIOLATED |
| FH-C_k4_E1 | 1 | lfc | 32 | 3 | 0.1038 | frozen | 2.50 [1.62, 3.67] (25/1000) | HOLDS | HOLDS |
| T-up_A4 | 2 | stress | 64 | 5 | 0.0541 | random | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| T-down_A4 | 2 | stress | 64 | 5 | 0.0538 | random | 0.70 [0.28, 1.44] (7/1000) | HOLDS | HOLDS |
| H1_A4 | 2 | bank | 64 | 5 | 0.0539 | random | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| H2_A4 | 2 | bank | 64 | 5 | 0.0538 | random | 0.40 [0.11, 1.02] (4/1000) | HOLDS | HOLDS |
| V-A | 1 | primary | 64 | 5 | 0.0000 | survival | 1.45 [0.97, 2.08] (29/2000) | HOLDS | HOLDS |
| V-C | 1 | primary | 32 | 3 | 0.0000 | survival | 1.30 [0.85, 1.90] (26/2000) | HOLDS | HOLDS |

## catalysis: VALIDATED

By design: A (W 64, S 5: Phase 3 scope): VALIDATED; C (W 32, S 3: comparison): VALIDATED

| cell | tier | role | W | S | x | binding | P | class | sec 3.75% |
|---|---|---|---|---|---|---|---|---|---|
| A1_k0 | 1 | primary | 64 | 5 | 0.0025 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A1_k1 | 1 | primary | 64 | 5 | 0.0630 | random | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A1_k2 | 2 | power | 64 | 5 | 0.1235 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A1_k4 | 2 | power | 64 | 5 | 0.2446 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A2_k0 | 2 | primary | 64 | 5 | 0.0025 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A2_k1 | 2 | primary | 64 | 5 | 0.0630 | random | 0.70 [0.28, 1.44] (7/1000) | HOLDS | HOLDS |
| A3_k0 | 2 | primary | 64 | 5 | 0.0003 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A3_k1 | 2 | primary | 64 | 5 | 0.0609 | random | 0.00 [0.00, 0.37] (0/1000) | HOLDS | HOLDS |
| A3_k2 | 2 | power | 64 | 5 | 0.1216 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A3_k4 | 2 | power | 64 | 5 | 0.2429 | random | 100.00 [98.78, 100.00] (300/300) | - | - |
| A4_k0 | 1 | primary | 64 | 5 | 0.0003 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A4_k1 | 1 | primary | 64 | 5 | 0.0609 | random | 1.12 [0.61, 1.87] (14/1250) | HOLDS | HOLDS |
| A4_k2 | 1 | power | 64 | 5 | 0.1216 | random | 8.70 [7.03, 10.62] (87/1000) | - | - |
| A4_k4 | 1 | power | 64 | 5 | 0.2429 | random | 68.60 [65.62, 71.47] (686/1000) | - | - |
| A5_k0 | 1 | primary | 64 | 5 | 0.0003 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| A5_k1 | 1 | primary | 64 | 5 | 0.0609 | random | 0.70 [0.28, 1.44] (7/1000) | HOLDS | HOLDS |
| A5_k2 | 2 | power | 64 | 5 | 0.1216 | random | 6.67 [4.12, 10.11] (20/300) | - | - |
| C4_k0 | 1 | primary | 32 | 3 | 0.0003 | random | 0.00 [0.00, 0.74] (0/500) | HOLDS | - |
| C4_k1 | 1 | primary | 32 | 3 | 0.0609 | random | 0.56 [0.23, 1.15] (7/1250) | HOLDS | HOLDS |
| C4_k2 | 1 | power | 32 | 3 | 0.1216 | random | 7.80 [6.21, 9.64] (78/1000) | - | - |
| C4_k4 | 1 | power | 32 | 3 | 0.2429 | random | 42.50 [39.41, 45.63] (425/1000) | - | - |
| L-A1_random | 1 | lfc | 64 | 5 | 0.0630 | random | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| L-A1_wait_only | 1 | lfc | 64 | 5 | 0.0605 | wait_only | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| L-A1_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.0605 | contingency_shuffled_replay | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| G-A1_random | 1 | lfc | 64 | 5 | 0.0639 | novel:random | 0.10 [0.00, 0.56] (1/1000) | HOLDS | HOLDS |
| G-A1_wait_only | 1 | lfc | 64 | 5 | 0.0616 | novel:wait_only | 0.20 [0.02, 0.72] (2/1000) | HOLDS | HOLDS |
| L-A4_random | 1 | lfc | 64 | 5 | 0.0609 | random | 1.60 [0.92, 2.59] (16/1000) | HOLDS | HOLDS |
| L-A4_wait_only | 1 | lfc | 64 | 5 | 0.0584 | wait_only | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| L-A4_contingency_shuffled_replay | 1 | lfc | 64 | 5 | 0.0608 | contingency_shuffled_replay | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| G-A4_random | 1 | lfc | 64 | 5 | 0.0618 | novel:random | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| G-A4_wait_only | 1 | lfc | 64 | 5 | 0.0595 | novel:wait_only | 1.20 [0.62, 2.09] (12/1000) | HOLDS | HOLDS |
| L-C4_random | 1 | lfc | 32 | 3 | 0.0609 | random | 1.50 [0.84, 2.46] (15/1000) | HOLDS | HOLDS |
| L-C4_wait_only | 1 | lfc | 32 | 3 | 0.0584 | wait_only | 1.20 [0.62, 2.09] (12/1000) | HOLDS | HOLDS |
| L-C4_contingency_shuffled_replay | 1 | lfc | 32 | 3 | 0.0608 | contingency_shuffled_replay | 2.20 [1.38, 3.31] (22/1000) | HOLDS | HOLDS |
| G-C4_random | 1 | lfc | 32 | 3 | 0.0618 | novel:random | 1.80 [1.07, 2.83] (18/1000) | HOLDS | HOLDS |
| G-C4_wait_only | 1 | lfc | 32 | 3 | 0.0595 | novel:wait_only | 1.50 [0.84, 2.46] (15/1000) | HOLDS | HOLDS |
| FH-A_kinf_E4 | 1 | lfc | 64 | 5 | 0.1109 | frozen | 2.80 [1.87, 4.02] (28/1000) | HOLDS | UNRESOLVED |
| FH-A_kinf_E1 | 1 | lfc | 64 | 5 | 0.1109 | frozen | 1.50 [0.84, 2.46] (15/1000) | HOLDS | HOLDS |
| FH-A_k4_E4 | 1 | lfc | 64 | 5 | 0.1109 | frozen | 3.50 [2.45, 4.83] (35/1000) | HOLDS | UNRESOLVED |
| FH-A_k4_E1 | 1 | lfc | 64 | 5 | 0.1109 | frozen | 2.30 [1.46, 3.43] (23/1000) | HOLDS | HOLDS |
| FH-C_kinf_E4 | 1 | lfc | 32 | 3 | 0.1109 | frozen | 3.40 [2.37, 4.72] (34/1000) | HOLDS | UNRESOLVED |
| FH-C_kinf_E1 | 1 | lfc | 32 | 3 | 0.1109 | frozen | 3.60 [2.53, 4.95] (36/1000) | HOLDS | UNRESOLVED |
| FH-C_k4_E4 (R3 ext) | 1 | lfc | 32 | 3 | 0.1109 | frozen | 4.26 [3.83, 4.73] (341/8000) | HOLDS | VIOLATED |
| FH-C_k4_E1 | 1 | lfc | 32 | 3 | 0.1109 | frozen | 3.10 [2.12, 4.37] (31/1000) | HOLDS | UNRESOLVED |
| T-up_A4 | 2 | stress | 64 | 5 | 0.0601 | random | 0.80 [0.35, 1.57] (8/1000) | HOLDS | HOLDS |
| T-down_A4 | 2 | stress | 64 | 5 | 0.0613 | random | 0.20 [0.02, 0.72] (2/1000) | HOLDS | HOLDS |
| H1_A4 | 2 | bank | 64 | 5 | 0.0608 | random | 0.30 [0.06, 0.87] (3/1000) | HOLDS | HOLDS |
| H2_A4 | 2 | bank | 64 | 5 | 0.0610 | random | 0.30 [0.06, 0.87] (3/1000) | HOLDS | HOLDS |
| V-A | 1 | primary | 64 | 5 | 0.0000 | survival | 1.55 [1.06, 2.19] (31/2000) | HOLDS | HOLDS |
| V-C | 1 | primary | 32 | 3 | 0.0000 | survival | 2.00 [1.43, 2.71] (40/2000) | HOLDS | HOLDS |

## Multiplicity, model A4 (alpha_family 0.05)

| rule | global null K 4 | K 1 | shared worlds K 4 | 6 arms (upper) | draft structure (upper) |
|---|---|---|---|---|---|
| base | 16.80 [12.38, 22.02] (42/250) | 5.60 [3.10, 9.22] (14/250) | 11.00 [7.02, 16.18] (22/200) | 66.83 | 57.30 |
| holm | 4.80 [2.50, 8.23] (12/250) | 4.40 [2.22, 7.74] (11/250) | 4.00 [1.74, 7.73] (8/200) | 25.56 | 24.93 |
| confirm | 0.00 [0.00, 1.46] (0/250) | 0.00 [0.00, 1.46] (0/250) | 0.00 [0.00, 1.83] (0/200) | 0.00 | 0.00 |
| pertype | 0.00 [0.00, 1.46] (0/250) | 0.00 [0.00, 1.46] (0/250) | 0.00 [0.00, 1.83] (0/200) | 0.00 | 0.00 |

Analytic bound (draft): {"per_claim_size_measured": 0.008, "claims_per_arm": 20, "bound_per_arm": 0.0012799999999999999, "bound_at_nominal_0.05": 0.05000000000000001}

## Multiplicity, model C4 (alpha_family 0.05)

| rule | global null K 4 | K 1 | shared worlds K 4 | 6 arms (upper) | draft structure (upper) |
|---|---|---|---|---|---|
| base | 14.40 [10.29, 19.37] (36/250) | 3.60 [1.66, 6.72] (9/250) | - | 60.66 | 50.11 |
| holm | 5.60 [3.10, 9.22] (14/250) | 2.80 [1.13, 5.68] (7/250) | - | 29.23 | 24.97 |
| confirm | 0.00 [0.00, 1.46] (0/250) | 0.00 [0.00, 1.46] (0/250) | - | 0.00 | 0.00 |
| pertype | 0.00 [0.00, 1.46] (0/250) | 0.00 [0.00, 1.46] (0/250) | - | 0.00 | 0.00 |

Analytic bound (draft): {"per_claim_size_measured": 0.00784, "claims_per_arm": 20, "bound_per_arm": 0.001229312, "bound_at_nominal_0.05": 0.05000000000000001}

