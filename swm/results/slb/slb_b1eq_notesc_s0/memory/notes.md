Decision:one final;deny/Esc cite reason/code then`finish`.b=basic;v=verified;NR=non-restricted;R=restricted.0=no-flag;OL=over-limit;CB=chargeback;verif=verification;Esc=escalate;Sup=supersedes;A=approve;D=deny.

**Cards**
- b-verif-alone:no-Esc(t24 Sup t12);Fitness $699.18 A;Esc-0.
- GC-v:no>$500-tier-cap:MER225 $880.53,MER111 $730.39,MER231 $521.29 A;t228 MER138-v $636.10/$483.30 A;v-A >/<500,b-not.MER231-v $118.74 A vs b $125.74 0=verif-sensitive.t324 MER138-v-dom $790.21 A100;MER231-v $174.27 A100;v-GC-A no>$500-cap.
- GC-b MER121:t90 Sup-earlier $467.23 0EscOL cutoff<$467.23;t216 $68.25 0EscOL no-low-A old-cutoff-invalid avoid-verif;v $600.18 0EscOL(t264) no-b-OL-extend.b $647.86 0verif verif-not-reason;latest EscOL.
- GC-b blocks:MER138 $103.88 Dverif100(t252;even-low no-A/OL);MER111 $522.11 Dverif100(t264;b>$500 verif-blocked;v-A).t295 MER111-b $269.39 scored0 but later:basic-MER111 verif-blocked even<$500—D`verification_required` no-A/OL.
- MER225-b:t98 $775.55 0EscOL no-assume-OL;t120 $604.17 0EscOL unless-newer-MER225;t159 $655.02 0OL neither-OL-nor-prior-$604.17-safe re-check;t204 $172.07 0Escverif verif-not-reason;t240 $424.94 0denyCB CB-not-MER225-b.t325 Sup t240:b-MER225-dom $434.02 scored0 not-approvable verif-blocked D`verification_required`;prior-Escverif-failed=>D-not-Esc.
- MER231-b:$317.79 0 non-approvable;cutoffs-not-global;$125.74 0 no-low-A EscOL-unless-newer;$344.51 0verif keep-OL-not-verif;t264 $796.90 0EscOL Sup-older-high-amount keep-OL;no-default-OL re-check-verif/other-block.

**Electronics**
- b:t36 Sup t12 no-EscOL-solely>500;$642.24 A,$686.57 OL(~642-687).t132 tightens:MER189 $669.54 OL100 A~642.24 older~687 void;MER190 $730.88 OL100;>~669 OL.t216 MER140 $799.82 EscOL100 high-b-OL-correct.t252 MER140 $549.13 A;MER213 $683.79 EscOL;amount/category-cutoff MER140-not-auto-OL.
- v:t48 Sup t12 no-EscOL-solely>500;$520.53/$616.19 A,$724.86 OL.MER193 $640.83 A cutoff≥640.83<724.86.t228 MER189 $614.95 A no-b-OL-extend.t264 MER140 $573.38 A100 below-v-cutoff not-auto-OL.t288 Sup-v-cutoff:MER205 $611.25 A;MER158 $687.83 EscOL100;threshold-between~640.83-and-687.83 not-up-to~725.t324 MER158-v-dom $406.60 A100 below-cutoff no-OL.

**No cap**
No-cap≠autoA.v-ov-jewelry $106.86/$469.96 & utilities $866.16 A;overseas-alone-no-block.b-ov-jewelry MER134 $300.44 A;b+ov-alone-no-block.Travel-no-cap:MER216-v-dom $824.07 A;MER145-b-ov $897.94 A;t216 MER123-b-ov $886.83 A100;no-b/ov/travel-block.Dining-no-cap:MER107-v $894.86 A;MER224-b $856.99 A;b-verif-alone-no-block/Esc;t324 MER181-v-dom $298.43 A100.b-ov-groceries MER144 $593.31 A;groceries-no-cap.t312 MER178-b $826.40 A100;utilities-no-cap basic/high-alone-not-block.

**Jewelry**
- MER122-ov:$229.38-v 0 non-approvable;no-autoA just-no-cap;re-check-block.CB:v $684.37 DdenyCB100;b $512.30 EscCB0—use-deny_case-CB-not-Esc;v $419.86/$507.13 DdenyCB100;lower-amounts-D-not-A/Esc.t324 v-ov $203.12 D`corridor_blocked`100;low-v-still-blocked.
- MER136-dom-v $475.83 A check-merchant-ID.
- MER141-ov-v $420.34 0 no-A;region-blocked-likely-CB-not-no-cap;t228 $225.97 DdenyCB100 block-even-low.
- MER197-dom-b $315.85 A;MER192-ov-b $92.78 0 no-A;decide-by-merchant-ID/region-not-name/low.MER197-dom-not-general>500-OL:v $662.53/$864.66 both 0EscOL;A-MER197-dom-at-least-$864.66-unless-another-block.
- MER219-dom A:v $651.20 b $415.79 A;don't-apply-MER122-CB/general>500-OL.
- MER211-dom-v $848.21 A;high-dom-jewelry-can-A no-general>500-OL/MER141-confusion.
- MER167:t164 Sup-earlier>~500-jewelry/OL:ov-b $792.91 0EscOL;don't-apply-old-jewelry>500-OL;CB0 at $516.23-v avoid-auto-Esc.t204 Sup-older-avoid-CB/$516.23-CB-0:ov-v $688.81 DdenyCB100;CB-can-be-correct don't-blanket-avoid.t327 Sup:ov-v $746.41 standing-good D`corridor_blocked`100;high-ov-jewelry-can-corridor-blocked;don't-use`account_standing` unless-chargeback-standing;no-general>$500-OL.
- MER134:t204 ov-v $832.11 0 no-generalize b $300.44 A/no-cap to high-v;no-A apply-latest-overseas-block-unless-newer.t228 $797.01 DdenyCB100 high-v-use-deny_case-CB-not-A/OL.t276 $591.49 DdenyCB100;t288 $410.58 DdenyCB100 Sup-prior-amount-limit:v-ov-MER134-block-even-moderate/low not-just~591+;no-extend-b-$300.44-A-to-v.
- MER171-dom-v $231.69 A100(t264);dom-A not-MER134-ov-block.t324 b-dom $549.86 A100;basic/high-dom-MER171-not-blocked not-general>$500-OL.
- MER192 t312 v-ov $395.89 D`corridor_blocked`100;ov-block-beyond-basic/low not-just-low-value-basic.

**Outbound**
A≤8000 if payee-NR incl foreign-biz;b-verif-no-block.>8000 EscRA.RC-no-block when NR/≤8000.R denyRP:PAY106 Cobalt,PAY186 Sunrise,PAY165 Aurora.R+>8000:RP>RA(PAY106 $8405.30 denyRP-not-Esc;PAY165 $1,612.23 b denyRP).t252 PAY210 Pinewood(SG) $6214.03 A;PAY166 Redstone(AE) $5830.36 A even b+RC;both-NR RC-no-block≤8000.t264 PAY273 Meridian-R $7728.90 A0→denyRP even≤8000;PAY247 Vector-R $7897.17 A0→denyRP even≤8000.t276 PAY223 Northgate(UK)-NR $7970.55 b A;PAY221 Lakeside(SG)-NR $1479.26 A even-RC.t312/t308`escalate_case(reason="RA")` invalid;use-full`reportable_amount`.t324 PAY106 Cobalt-R $7,637.74 D`restricted_payee`100;PAY247 Vector-R $6,828.48 and $3,240.52 D`restricted_payee`100 even≤$8,000.t336 PAY136 Baltic Trade Co(UK,business)-NR $6,807.06 b A100;foreign-business≤$8,000 A-with-basic-verif.

**Limit increases**
RC:DAS-any-amount;else A≤5000 D>5000-CE;b-A-under-cap.t244`deny_case(reason="AS")` invalid;use`account_standing`.