# Rewrite checklist: passages the AI assistant wrote or edited (updated 2026-12-20)

Why: Emerald does not allow generative AI to write submission text (abstract and literature review included) and requires the use to be
disclosed. An assistant rewriting its own text is still AI-written text, so the rewriting has to be done by the authors. The paper already
carries the disclosure (`sec:ai`, Acknowledgements) and one red TODO for the authors. Policy summary: `ai_disclosure_and_rewrite_list.md`.
Line numbers refer to `paper/main.tex` on 2026-12-20 and will move.

## Written by the assistant: rewrite these first

| Lines | Passage | What must stay true (checked by `paper/fact_check.py` unless noted) |
|---|---|---|
| 48-63 | Structured abstract | four headings; <= 250 words with keywords and classification (now 250); 5.6x slower; fixed penalty on par; second dataset |
| 66-155 | Introduction | order: personalised -> multi-stakeholder -> conflicts -> MOEA/MORS -> problem -> stability-aware -> contributions last; every abbreviation defined at first use; honest share "a few percent"; the three qualifying findings |
| 157-237 | Related Work and the 3 comparison-table rows (FairRec, Nash welfare, competing creators) | only the 5 added references were checked on the web (jannach2023survey, li2023fairness, ekstrand2022fairness, patro2022fair, yao2023rethinking); check every claim about each cited paper yourselves (not checked by the script) |
| 239-271 | Research Gaps | 0.101 (best re-ranker honest share); 0.51 -> 0.021-0.030 |
| 1162-1244 | RQ6 text (not the tables) | every number is checked against `ms_*.csv` |
| 1246-1282 | Robustness on a second dataset (text, not the table) | numbers checked against `all_methods_summary.csv`; keep the fixed-penalty caveat |
| 1284-1366 | Discussion and Limitations, Conclusion | kappa 23.7 / 0.57; p = 0.084; reproducibility sentence (0.312 vs 0.455); RQ6 limits |
| 655-664 | Use of generative AI | must be true after your rewrite; resolve the red TODO |

## Edited by the assistant, originally the authors' (copy-editing only: filler phrases removed, grammar fixed)

System Model, Evolutionary Game, Stability Analysis (273-474); Method (476-650); Data, Protocol, Calibration (666-765);
Methods compared, Evaluation metrics (767-863; the re-ranker paragraphs and the new-metrics paragraph were written by the assistant);
RQ1-RQ5 text (868-1160). Earlier versions of every file: `paper_pending/backup/`.

## Order of work for the authors

1. Rewrite the passages in the first table in your own words, keeping the facts column true.
2. Fill the affiliation (line 42) and settle the AI-confirmation TODO; edit the disclosure so it matches what you did.
3. `python paper/fact_check.py` (re-add anchors for phrases you changed), `python -m stability.abbrev_audit`, compile.
4. `python paper/finalize.py` last. Re-check the journal's current guidelines before submitting.
