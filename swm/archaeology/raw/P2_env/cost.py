# Off-peak DeepSeek-flash costs per episode (acting) and per learning episode (learner), USD.
envs = [  # name, c_act, c_learn, basis
 ("SLB banking_l1/l2 (dev)", 0.0011, 0.0005, "measured"),
 ("SLB retail_l1 (dev)", 0.0015, 0.0006, "measured act; learner inferred"),
 ("SLB banking_l3 (reserved)", 0.0013, 0.0005, "inferred from l2"),
 ("SLB retail_l2/l3 (reserved)", 0.0025, 0.0008, "inferred (F1: 1.5-2x retail_l1)"),
 ("AutomationBench", 0.035, 0.010, "measured act (F2, pilot); learner from pilot"),
 ("AppWorld", 0.030, 0.010, "inferred, +-2x"),
 ("tau-bench retail (agent+user sim)", 0.012, 0.003, "inferred"),
 ("ALFWorld (text)", 0.012, 0.003, "inferred ~30 steps"),
 ("ScienceWorld", 0.040, 0.003, "inferred ~70 steps"),
 ("TextWorld cooking", 0.008, 0.003, "inferred ~20 steps"),
 ("MiniHack (small rooms/quests)", 0.020, 0.003, "inferred ~50 steps"),
 ("BabyAI", 0.004, 0.002, "inferred ~15 steps"),
]
K=100; C=9
def cost(ca, cl, n_test, seeds, arms):
    eps = arms*seeds*(K + C*n_test)
    return eps, arms*seeds*(K*cl) + eps*ca
print("| environment | c_act/ep | full: 2 arms x 3 seeds, n_test=20 (episodes, $) | lite: 1 arm x 2 seeds, n_test=10 (episodes, $) | basis |")
for n,ca,cl,b in envs:
    e1,c1=cost(ca,cl,20,3,2); e2,c2=cost(ca,cl,10,2,1)
    print(f"| {n} | {ca:.4f} | {e1:,} eps, ${c1:,.2f} | {e2:,} eps, ${c2:,.2f} | {b} |")
