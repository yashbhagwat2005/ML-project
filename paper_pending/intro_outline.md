# Introduction: outline for comments 2 and 4 (an outline, not prose)

The current introduction (main.tex, `sec:intro`, 6 paragraphs) opens with multi-stakeholder goals and names NSGA-II,
NSGA-III and MOEA/D in the first paragraph, and puts the contributions in one very long sentence in the middle.
Comment 2 asks for basics first and the contribution last; comment 4 asks for clear definitions and not rushing to NSGA.
The authors' wording should be kept where it already works (project rule 9). Below is the order, what each paragraph must
establish, and which citations and facts already exist. Write the sentences yourselves.

| # | Paragraph | Must establish | Material that already exists |
|---|---|---|---|
| 1 | Personalised recommendation | what it is and what it optimises (predicted relevance for a user); expand **no** MOEA names yet | `koren2009matrix` (matrix factorisation), `jarvelin2002cumulated` (NDCG) |
| 2 | Multi-stakeholder recommendation | define it; name the three stakeholders and each one's goal: users want relevant lists, providers want exposure, the platform wants a healthy catalogue and engagement | `abdollahpouri2020multistakeholder`, `burke2017multisided` (current paragraph 1 has this) |
| 3 | Conflicts between the goals | give one concrete conflict per pair (e.g. relevance versus exposure of low-score providers; platform's observed utility versus true quality) and define the critical terms used later: exposure, observed score, true quality, cheating | `singh2018fairness`, `mehrotra2018fair`, `patro2020fairrec` |
| 4 | Multi-objective recommendation (MOEA, MORS) | why a multi-objective view is used; define MOEA and MORS at first use; then name NSGA-II, NSGA-III, MOEA/D with their expansions | `ribeiro2014multiobjective`, `zheng2022survey`, `deb2002nsga2`, `deb2014nsga3`, `zhang2007moead` |
| 5 | Multi-stakeholder rankers | what CPFair, P-MMF and similar methods do and the shared assumption: provider behaviour is fixed | `naghiaei2022cpfair`, `xu2023pmmf`, `saito2022fair` |
| 6 | The problem: providers adapt | strategic providers, manipulation (clickbait, fake engagement), why a policy that rewards it degrades; keep the authors' essay-grading analogy if they like it | current paragraphs 2 and 3; `benporat2018game`, `hron2023modeling`, `jagadeesan2023supply`, `yao2023bad` |
| 7 | Why "stability-aware", with a definition | define stability-aware: a ranking policy under which honesty is an evolutionarily stable strategy (a small group of cheaters earns less than honest residents and disappears) | `maynardsmith1973logic`; current paragraph 4 |
| 8 | The coupled evolutionary game | explain the coupling: providers imitate better-paid peers (population dynamics), the platform's policy sets the payoffs, and the optimiser must respect the resulting stability margin | `maynardsmith1982evolution`, `hofbauer1998evolutionary`, `traulsen2005coevolutionary` |
| 9 | Contribution (last) | itemise, one short sentence each, instead of one run-on sentence; see the list below | current paragraph 5; the numbers must stay those checked by `fact_check.py` |
| 10 | Findings and limits, then the outline of the paper | keep the two honest qualifications (fixed-penalty baseline on par; default boost too strong); add one sentence on the multi-stakeholder comparison once RQ6 is applied | current last paragraph |

## Contributions to itemise (all supported by the paper)

1. A model of multi-stakeholder recommendation with strategic providers as an evolutionary game (honest/cheating strategies, imperfect detector, imitation dynamics).
2. Stability analysis: the closed-form minimum penalty for honesty to be an ESS, the result that an uninformative detector cannot be compensated, and the exact expected imitation drift.
3. SA-NSGA-II: a stability margin (current and invasion) enforced through constrained domination, with Nash bargaining to pick the deployed policy.
4. A dynamic evaluation protocol on a fully observed dataset, with metrics computed on true quality.
5. Calibration of the manipulation and detector parameters from KuaiRec's behavioural signals.
6. A comparison with standard MOEAs, a fixed-penalty baseline and three published multi-stakeholder re-rankers (after RQ6 is applied), and a second dataset (only if item 11 finishes).

## Abbreviations to define in the introduction (see `abbreviation_audit.md`)

MOEA, MORS, NSGA-II, NSGA-III, MOEA/D, ESS, NDCG; also each method name used as an abbreviation (CPFair, P-MMF, PMOEA) when first mentioned.
Do not write the abbreviation for "multi-stakeholder recommender systems"; write the phrase.
