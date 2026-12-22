# Facts for the KuaiRand-Pure robustness note (authors write the prose)

All numbers from results/kuairand/stability/all_methods_summary.csv, 10 seeds x 50 rounds, 13 methods.
Replay check: 130 runs, honest share exact, no round differs in NDCG beyond 1e-6.
Setup: 2,000 users (>= 30 slate videos), 7,490 videos, 6,440 providers, 832 eligible (>= 2 videos),
250 strategic per seed; each user's candidate set is their randomly exposed slate (mean 85.3, min 30).
Default parameters, predictor = KuaiRec MF settings untuned. Quality is low in absolute terms (relevance-only AUC 0.411, oracle 0.957).

Holds (Holm p <= 0.023, 10/10 seeds): SA-NSGA-II final honest share 0.714 vs 0.147 NSGA-II, 0.154 NSGA-III,
0.137 MOEA/D, 0.185 SA-NSGA-II objective-only, 0.102 CPFair/relevance-only, 0.079 P-MMF, 0.087 PMOEA.
AUC 0.376 vs NSGA-II 0.372 (+0.004, p_holm 0.023); not significant vs MOEA/D (0.378) and fixed penalty (0.375).
P-MMF and PMOEA have lower quality (0.319, 0.343); CPFair = relevance-only (0.411).

Caveats to state: NSGA-II + fixed penalty has a HIGHER honest share (0.916 vs 0.714, significant) at equal quality;
SA-NSGA-II is 118 s/round vs 17 s for NSGA-II; 93.4% of its rounds had a feasible solution.
Do not say it beats every MOEA on quality here (it does not: MOEA/D 0.378 is higher, n.s.).
