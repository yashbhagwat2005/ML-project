# What is left to do (as of 2026-12-22)

State of the paper: `paper/main.tex` compiles to 27 pages with no undefined references, duplicate labels or overfull boxes (checked in a fresh
folder from `paper/stability_paper_overleaf.zip`), and `python paper/fact_check.py` passes (abstract 250 of 250 words). Everything below needs the
authors, or a decision by them. The assistant did not fill any of it in.

## 1. Authors only (red TODOs in `main.tex`)

- [ ] **Affiliations, institution, city, country and e-mail addresses** (line 42, title block).
- [ ] **Confirm the AI-use paragraph** (line 669, `sec:ai`): that the authors reviewed, edited and approve all text and results and take full
      responsibility. Then edit the paragraph to what is true, and delete the red note.
- [ ] **Comparison table, last three rows** (lines 236-238): 9 cells say `check in paper`. Read the papers and fill the stakeholders, detector,
      stability-condition and search cells for: creator incentives (Hron et al.; Jagadeesan et al.), reward schemes (Yao et al., rethinking),
      and strategic classification / performative prediction (Hardt et al.; Perdomo et al.). Only the strategic-providers cell of each row is filled,
      and it comes from the paper's own related-work text.

## 2. Journal and policy

- [ ] **Re-check the journal's current AI policy and author guidelines before submitting.** `ai_disclosure_and_rewrite_list.md` assumes an Emerald
      journal, whose policy forbids generative AI from writing any part of a submission, including the abstract and literature review. The paper
      currently discloses that an AI assistant drafted and edited parts of the text and that its wording was edited with the humanizer skill.
      Whether that is acceptable is for the authors and the journal to decide; the alternative is to rewrite those passages by hand
      (the list is in `ai_disclosure_and_rewrite_list.md`).
- [ ] **Check the 250-word abstract limit against the journal's own guidelines.** The limit used (250 words including keywords and classification) comes
      from the reviewers' comment. No journal guidelines are saved in the repo. The abstract is at exactly 250, so any edit needs a word trimmed.
- [ ] **Match the disclosure to what happened.** The draft disclosure in `ai_disclosure_and_rewrite_list.md` also asks for the tool and version in the
      Methods and Acknowledgements; both are in the paper now. Re-read them at submission.

## 3. Writing the authors may still want

- [ ] **Wider related-work review.** Only literature already cited is covered; the authors may want a longer review.
- [ ] **Read the humanised passages once.** The abstract, introduction, related work, conclusion and AI-use paragraph were edited with the humanizer
      skill (`humanizer_edits_2026-12-20.md`), plus the 2026-12-22 additions (second-dataset sentences, comparison-table rows, reproducibility
      paragraph). All numbers in them are checked by `fact_check.py`, but the wording is not the authors' own.
- [ ] **Response to reviewers.** `response_to_reviewers.md` is a draft and not for sending as is.

## 4. Open technical question

- [ ] **Why SA-NSGA-II on KuaiRec does not reproduce bit for bit after round 0** (policy weights differ by up to ~0.1 in the first rounds, final honest
      share 0.312 vs 0.455 for seed 0). The cause is not established, and the paper says so without guessing. The final-share gap (0.143) is of the size of
      the across-seed spread (sd 0.127), not clearly inside it. Finding the cause is optional for submission.

## 5. Optional clean-up

- [ ] 28 Underfull-box notices in the comparison table (loose lines in the narrow text columns); cosmetic only. Fixing means widening columns or
      shortening cell text, and it changes how the table looks.
- [ ] `abbrev_audit` lists KuaiRand-Pure as "never defined". Expected: it is a dataset name (see `NOTES.md` section K).
- [ ] Known stale items that do not affect the paper: `stability/make_report.py` PDF, `paper/figures/fig_heatmap.*` (unused).

## 6. Before submission, in this order

1. Fill or remove every red TODO above and rebuild.
2. `python paper/fact_check.py` (must print all checks passed; keep the "no mention of OMNI-BAR" checks).
3. Compile from a fresh folder and check for undefined references, duplicate labels and over-wide tables.
4. `python paper/finalize.py` last, then use `paper/stability_paper_overleaf.zip` (Overleaf: New Project, Upload Project).

Rules to keep in mind: the paper must never mention OMNI-BAR or anything related to it; numbers come from files, not memory; do not claim the main
table is calibrated (AGENTS.md section 6).
