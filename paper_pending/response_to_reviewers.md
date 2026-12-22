# Response to reviewers (DRAFT, staged, not for sending yet)

Manuscript: *Stability-Aware Multi-Stakeholder Recommendation: Coupling Evolutionary Game Dynamics with NSGA-II*

Thank you for the detailed comments. Below, each comment is quoted in short, followed by our response and
where the change is in the revised manuscript. Section names are used instead of numbers because the numbering
is fixed only after the final compile.

> **How to use this draft.** Items marked **[DONE]** describe changes that already exist in the manuscript or in the
> staged text and are backed by files in the repository. Items marked **[PENDING]** must not be sent as written:
> the change has not been made yet, and the text under them lists what has to be true before the response can claim it.
> Replace every `[...]` placeholder, then delete this box.

## Summary of status (internal, delete before sending)

| # | Comment | Status | Where it lives now |
|---|---|---|---|
| 1 | Structured abstract, at most 250 words | DONE | in `paper/main.tex`, 250 words including keywords and classification (updated 2026-12-22; 224 words for the abstract text alone) |
| 2 | Introduction restructured | DONE (2026-12-20) | `sec:intro` rewritten in `paper/main.tex` following `intro_outline.md`; contributions itemised last |
| 3 | Abbreviations defined at first use | DONE | in `paper/main.tex`; audit: only the dataset name KuaiRand-Pure has no expansion (it is a name) |
| 4 | Introduction: grounding, stakeholder goals and conflicts | DONE (2026-12-20) | same rewrite as 2 |
| 5 | Related work and comparison table | DONE (2026-12-20) | related work rewritten with 5 added, checked references; the 3 empty table rows filled |
| 6 | Separate research-gaps section | DONE | new section in `paper/main.tex` |
| 7 | At least two algorithms | DONE | in `paper/main.tex` |
| 8 | Multi-stakeholder baselines, dataset and metrics | DONE | in `paper/main.tex` (RQ6) |
| 9 | Provider statistics | DONE | in `paper/main.tex` |
| 10 | Chromosome representation and parameters | DONE | in `paper/main.tex` |
| 11 | A second dataset | DONE (2026-12-20) | KuaiRand-Pure, all 13 methods x 10 seeds; table and short note in `sec:robust` (the note is deliberately short; the fixed penalty beats SA-NSGA-II on honest share there) |

Note: the sections below this table were written before the 2026-12-20 changes; the **[PENDING]** markers for comments 2, 4, 5 and 11 are out of date.

---

## Comment 1. Abstract

*"Revise the abstract ... Purpose, Design/methodology/approach, Findings, Originality ... no more than 250 words
including keywords and article classification; highlight challenges and the proposed solution, avoid rigorous mentions of statistical data."*

**[PENDING]** Before this response can claim the change: the abstract must use the four required headings, state the challenge
(providers can manipulate scores, standard multi-objective ranking then loses honest providers) and the proposed solution,
report only the key outperforming results without dense statistics, and be at most 250 words in total including keywords and
article classification. Check the word count with a script, not by eye.

## Comment 2. Introduction starts from basics

*"Introduction needs revision ... start from basics and gradually make progress towards MOEA, MORS and MSRS and lastly the primary contribution."*

**[PENDING]** Needed: the introduction runs from personalised recommendation, to multi-objective recommender systems and the
evolutionary algorithms used for them, to multi-stakeholder recommender systems, to stability, and ends with the contribution.
(Write the term in full. Do not use the abbreviation MSRS: it is reserved in this repository and the paper checker rejects it.)

## Comment 3. Abbreviations

*"Abbreviations should be defined on their first appearance."*

**[PENDING]** Needed: a pass over abstract and body so that each abbreviation (for example MOEA, MORS, ESS, NDCG, MF, AUC, KuaiRec items)
is spelled out at first use, including in the abstract.

## Comment 4. Introduction grounds the work

*"Briefly define and discuss the dynamics of personalized and multi-stakeholder recommendation ... why stability aware ... the coupling evolutionary game ... clarity of stakeholders' goals, conflicts within goals and critical terms ... do not be in a rush to discuss NSGA."*

**[PENDING]** Needed: definitions of personalised and multi-stakeholder recommendation, the three stakeholders and their goals
(users: relevant lists; providers: exposure; platform: observed utility), where the goals conflict, a definition of "stability-aware"
(honesty is an evolutionarily stable strategy under the platform's ranking policy), and the coupled evolutionary game. NSGA-II should
appear only after that.

## Comment 5. Related work and comparison table

*"Related work needs substantial improvement ... diverse state-of-the-art models from Personalized recommendation, MORS and MSRS ... a comparative table highlighting the novelty."*

**[PARTLY DONE]** Already in the manuscript (Related Work): sentences on CPFair (Naghiaei et al., SIGIR 2022), P-MMF (Xu et al., WWW 2023) and
PMOEA (Cui et al., J. Parallel Distrib. Comput. 2017), and their bibliography entries.
**Still needed:** a substantially wider review of personalised, multi-objective and multi-stakeholder models, and the comparison table
(columns suggested: stakeholders considered, handles strategic providers, uses a detector, stability guarantee, evaluation on true quality).
Only list works the authors have read, with checked citations.

## Comment 6. Research gaps

*"No research gaps have been presented as a separate section."*

**[PENDING]** Needed: a separate section stating the gaps. The ones supported by this work: existing multi-stakeholder rankers treat provider
behaviour as fixed (see the baselines in the new comparison), and static multi-objective search does not preserve honesty once providers adapt
(Results, RQ1).

## Comment 7. At least two algorithms

*"This manuscript needs at least two algorithms ... a suitable algorithm for modelling system goals and stability analysis."*

**[DONE]** We added two algorithms in the Method section, next to the existing dynamic-loop algorithm (Algorithm 1):
- **Algorithm 2, fitness of a candidate policy: system goals and stability margins.** It computes the three system goals (observed user utility,
  exposure Gini, provider coverage) and the stability analysis (the current margin and the invasion margin, averaged over detector draws),
  and returns the objectives and the constraint value.
- **Algorithm 3, selecting the deployed policy from the front.** Nash bargaining over the stakeholders' utilities, with a knee-point fallback.

## Comment 8. Multi-stakeholder baselines, dataset and metrics

*"Include MSRS-based baseline model and ... a dataset consisting of multi-stakeholder information and experimentally validate ... against these ... models over relevant evaluation metrics."*

**[DONE, text staged]** We added three published multi-stakeholder / fairness-aware re-rankers as baselines, run on KuaiRec (whose provider
information is the video author) under the same protocol as the other methods (10 seeds, 50 rounds, same strategic providers):
- **CPFair** (consumer and producer fairness re-ranking), the authors' released linear programme. Because at its official weights it behaves like the
  relevance-only policy, we also report it with its fairness weights multiplied by 10^5 (one multiplier, not tuned).
- **P-MMF** (provider max-min fairness), the authors' allocation loop. Providers are the video authors. We solve its dual-update quadratic programme
  in closed form because the official solver is too slow at 2,031 providers; we verified the solution against the optimality conditions and the allocation
  against the official code.
- **PMOEA** (multi-objective evolutionary algorithm), reimplemented from the paper because no code is released, with a provider-exposure-equity objective added
  by us so that it is multi-stakeholder, and a smaller budget than the paper's.

We added four metrics for the multi-stakeholder side: provider exposure entropy, the share of exposure of the top 10% of providers, the Gini of per-user NDCG
(consumer side), and the correlation between a provider's exposure and the quality of its videos, besides the existing coverage, exposure Gini and P10 user NDCG.

Findings (KuaiRec, mean over 10 seeds; numbers are in the new RQ6 tables):
- SA-NSGA-II has the highest long-run true utility (0.791 against 0.762 for the best baseline) and the highest final honest share (0.357 against at most 0.101),
  and the lowest share of exposure going to cheaters (0.087). The honest-share advantage holds in all 10 seeds against every baseline; the utility advantage holds in all 10 seeds
  against P-MMF and in 9 of 10 against each other baseline (Holm-corrected p up to 0.049).
- P-MMF is the best on provider-side exposure (coverage 1.000, entropy 0.961), at a large cost to users (true utility 0.473) and without restoring honesty (0.101).
- SA-NSGA-II spreads exposure less evenly than P-MMF, NSGA-II, PMOEA and CPFair with larger weights, and it is the slowest method. We state this in the Limitations.

Limits that the revised text states: none of the baselines uses the cheater detector (they were not designed to); PMOEA is a reimplementation; the baselines'
numbers were produced on a predictor re-trained for this comparison.
**Before sending:** apply `paper_pending/rq6_draft.tex` and the other staged blocks, re-run the paper checker, and confirm these numbers against the final tables.

## Comment 9. Provider statistics

*"Dataset description at 7.1 does not provide statistical description regarding the providers."*

**[DONE]** The Data subsection now contains a provider-statistics table and text. Providers are the video authors: 2,031 providers for 3,327 videos in the small matrix
(mean 1.64 videos per provider, median 1, maximum 28). 1,508 of them (74%) have a single video; the 256 providers with at least three videos (the ones that may be strategic) own
39% of the videos, and 30% of them (77) are strategic in each seed. The table also gives the mean and spread of true quality per provider and the mean short-play share.

## Comment 10. How providers enter the population; chromosomes and parameters

*"Methodology to include provider within population needs to be clarified such as how chromosomes were represented and what evolutionary parameters were used."*

**[DONE]** A new subsection, "Encoding and evolutionary parameters", and a parameter table clarify this. The providers are the population of the evolutionary game, not the
individuals of the genetic algorithm: their state is a strategy vector (honest or cheat), which changes only through the imitation rule. The chromosome of NSGA-II is the platform's ranking policy,
a real-valued vector of three weights in [0, 1] (observed score, exposure boost, detector penalty). It does not grow with the number of providers. Fitness is computed from the exposures and payoffs
that a policy produces for the current provider strategies (Algorithm 2). The table gives: population 50; 50 generations in the first round and 10 in later rounds with a warm start;
simulated binary crossover (probability 0.9, distribution index 15); polynomial mutation (index 20); binary tournament selection with constrained domination; the margin constraint with safety margin 0.05;
300 sampled users per evaluation; 3 detector draws per margin; invasion fraction 0.05; and the settings of NSGA-III and MOEA/D.

## Comment 11. A second dataset

*"Experimental discussion over only one dataset may not be sufficient; consider including at least one more suitable MSRS dataset."*

**[IN PROGRESS, do not claim yet]** We chose KuaiRand-Pure (same platform family; video authors are the providers; it contains randomly exposed videos, which give unbiased ground truth).
Its ground truth is sparse, so the setting differs from KuaiRec and the response must say so: each user's candidate list is their randomly exposed videos (at least 30 per user; a random sample of 2,000 users),
true quality uses the same definition as for KuaiRec, providers with at least two videos may be strategic (at least three leaves only 131 providers), and the predictor is the same untuned matrix factorisation
(correlation with true quality 0.31 against 0.58 on KuaiRec).
**Before this response can claim the change:** the full runs must finish; the results, the dataset description and the limitations (weaker predictor, sparse ground truth, relaxed eligibility, no calibration or
theory check on this dataset) must be in the manuscript; and the conclusions must be stated as the runs show them. A first look at one seed of four fast methods suggests the honest share may not collapse
for the relevance-only policy on this dataset, unlike on KuaiRec; do not write anything about this until the full runs are analysed.

---

## Before sending (internal checklist, delete before sending)

1. Apply all staged text to `paper/main.tex` in one pass (see `paper_pending/NOTES.md`), then `python paper/fact_check.py` (must pass, including the no-mention checks) and `python paper/finalize.py`.
2. Compile the LaTeX (not done anywhere yet) and fix every undefined reference, including the one to the new RQ6 section.
3. Replace section names with numbers, fill every `[...]`, and re-read each [DONE] statement against the final manuscript.
4. Check the journal's policy on AI assistance and add the disclosure it asks for to the manuscript and the submission form.
5. Do not mention the project's other work in this letter or in the manuscript (see the repository's hard rule).

