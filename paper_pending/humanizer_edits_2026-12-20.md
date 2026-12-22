# Humanizer pass on the passages from the rewrite list (2026-12-20)

Status: **APPLIED to `paper/main.tex` on 2026-12-20** (backup: `backup/main_before_humanizer_2026-12-20.tex`; `fact_check.py` passed). Each block gives the current text (OLD) and the proposed text (NEW).
Rules followed: numbers, citations, labels, and terms are untouched; nothing about OMNI-BAR appears; the abstract stays under 250 words.
After applying, run `python paper/fact_check.py` (some checks look for exact phrases).
Tool: the `humanizer` skill (blader/humanizer), run in Claude Code.

Passages left unchanged because no pattern applied: the 3 comparison-table rows (CPFair, P-MMF, PMOEA; terse factual cells),
Research Gaps (G1-G4 and the closing paragraph), RQ6 text, the robustness note, the second and third paragraphs of the Discussion
and the Conclusion except one word.

---

## 1. Abstract (Purpose)

OLD
```
We aim to keep honesty stable under such policies.
```
NEW
```
We ask how a ranking policy can keep honesty stable.
```
Why: states the question instead of announcing an aim.

## 2. Introduction

### 2a. Paragraph 1, last sentence
OLD
```
Optimising
relevance alone, however, ignores that a recommender system serves several parties at once.
```
NEW
```
Optimising
relevance alone ignores that a recommender system serves several parties at once.
```

### 2b. Paragraph 2, opening
OLD
```
Three stakeholders matter. Users want relevant lists,
```
NEW
```
A recommender system has three stakeholders. Users want relevant lists,
```
Why: removes the short staged opener.

### 2c. Paragraph 3, first sentences (merged)
OLD
```
A multi-objective view is the natural way to handle such conflicts. Multi-objective recommender
systems (MORS) optimise several objectives at once and return a set of non-dominated trade-offs, the
Pareto front~\cite{ribeiro2014multiobjective,zheng2022survey}.
```
NEW
```
Multi-objective recommender systems (MORS) handle such conflicts by optimising several objectives at
once and returning a set of non-dominated trade-offs, the
Pareto front~\cite{ribeiro2014multiobjective,zheng2022survey}.
```
Why: the first sentence only announced the second.

### 2d. Paragraph 4, structural reason (merged)
OLD
```
Standard MOEAs can't see this
problem, for a structural reason. Their objectives are computed on observed scores, which cheating
inflates, so penalising a cheating provider removes items with high observed scores and lowers the
observed utility. The high-utility end of the Pareto front is therefore populated by low-penalty
policies, under which cheating pays.
```
NEW
```
Standard MOEAs can't see this
problem, because their objectives are computed on observed scores, which cheating inflates.
Penalising a cheating provider removes items with high observed scores and lowers the observed
utility, so the high-utility end of the Pareto front is populated by low-penalty
policies, under which cheating pays.
```
Why: "for a structural reason" promised an explanation and then waited a sentence to give it.

## 3. Related Work

### 3a. Strategic providers, first sentence
OLD
```
A growing literature models content providers as strategic agents
who compete for exposure.
```
NEW
```
Several papers model content providers as strategic agents
who compete for exposure.
```
Why: "a growing literature" is an unsupported trend claim; the next sentences name the papers.

### 3b. Lead-in to the comparison table
OLD
```
Table~\ref{tab:comparison} summarises how the methods compared in this paper, and three closely related
lines of work, differ from SA-NSGA-II.
```
NEW
```
Table~\ref{tab:comparison} compares SA-NSGA-II with the methods in this paper and with three closely related
lines of work.
```

## 4. Discussion

(No pattern needed changing; the text is left as it is.)

## 5. Conclusion

OLD
```
The propositions correctly
predict that detection quality is vital, and the closed form summarises the mean payoff gap almost
exactly.
```
NEW
```
The propositions correctly
predict that detection quality matters, and the closed form summarises the mean payoff gap almost
exactly.
```
Why: "vital" was the stock word; the supporting result (Proposition 3) is in the text.

## 6. AI-use paragraph (Section sec:ai)

I did **not** shorten or soften this. One true fact is added: the wording of the drafted passages was
edited with a rewriting skill. The TODO for the authors stays.

OLD
```
It also drafted and edited parts
of the manuscript text: the structured abstract, the introduction, the related-work and research-gaps
sections, the description of the multi-stakeholder comparison and of the second dataset, and the
discussion.
```
NEW
```
It also drafted and edited parts
of the manuscript text: the structured abstract, the introduction, the related-work and research-gaps
sections, the description of the multi-stakeholder comparison and of the second dataset, and the
discussion. The wording of these passages was then edited with a writing-style skill (humanizer) run
in Claude Code.
```
