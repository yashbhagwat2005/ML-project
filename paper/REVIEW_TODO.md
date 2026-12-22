# Reviewer comments: to-do list

Source: "Review Comments_MSRS.pdf". Tick items as they are done: `- [x]`.
Hard rule (AGENTS.md): `paper/main.tex` must never mention OMNI-BAR, MSRS (its old name), CAPE, DOPM,
PSNR filter, weighted roulette, KS selector, BARGAIN-Rec or MovieLens-100K. `python paper/fact_check.py`
must print 0 FAIL after every edit.

## Text-only changes

- [x] 1. Abstract: structured abstract APPLIED, second-dataset sentence added (249 words incl. keywords and classification; checked by fact_check).
- [x] 2. Introduction restructure: DONE in main.tex (basics first, definitions at first use, itemised contributions, findings, roadmap). Outline: paper_pending/intro_outline.md.
- [x] 3. Abbreviations: all 21 candidates defined at first use (audit: 0 left). Re-run `python -m stability.abbrev_audit` after any edit.
- [x] 4. Introduction grounding: DONE (definitions of exposure, observed score, true quality, cheating, stability-aware; coupled game).
- [~] 5. Related work: text and comparison table APPLIED; 3 extra rows added with red TODO cells. Open for the authors: read those papers and fill the red cells; wider literature review.
- [x] 6. Research gaps: section APPLIED (Research Gaps, after Related Work).

## Method additions

- [x] 7. Second algorithm: added Algorithm 2 (fitness: system goals + stability margins) and Algorithm 3 (Nash/knee selection). Needs a LaTeX compile check.
- [x] 10. Chromosome encoding and evolutionary parameters: new subsection + Table (sec:encoding, tab:evo). Compile check pending.

## New experiments

- [x] 8. Multi-stakeholder baselines + metrics: APPLIED (RQ6 subsection, 3 tables, Methods/Limitations/replay text; fact_check extended).
- [x] 9. Provider statistics: done. Data downloaded, prepared, table generated, 4 numbers added to fact_check (all pass). Run `python paper/finalize.py` at the end to inline the table.
- [x] 11. Second dataset: KuaiRand-Pure runs finished; text is in main.tex (Robustness subsection, abstract, introduction, discussion, conclusion).

## Open issues

1. "MSRS" means multi-stakeholder recommender systems to reviewers, but is OMNI-BAR's old name here; write it out in full, never the abbreviation.
2. MovieLens-100K is banned from the paper; pick a new second dataset.
3. Item 8 baselines must not be OMNI-BAR, KS selector or BARGAIN-Rec.
4. Items 8 and 11 need many compute hours and a new dataset adapter.





- [x] LaTeX compile check: done 2026-12-19 (MiKTeX installed; 25 pages; no undefined refs; five over-wide tables fixed). See paper_pending/NOTES.md section H.

## Still open (authors only)
- Affiliations, institution and e-mails (red TODO in the title block).
- Confirm the authors reviewed and approve the AI-use paragraph (red TODO in `sec:ai`).
- Re-check the journal's current AI policy before submitting.
- Fill the red `\todo{check in paper}` cells in the last three rows of the comparison table after reading those papers.
- Cause of the non-bit-reproducible SA-NSGA-II rounds on KuaiRec (reported as not established).

