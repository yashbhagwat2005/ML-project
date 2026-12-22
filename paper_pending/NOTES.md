# Paper changes: what is done, what waits until the end

Rule for now: **do not edit `paper/main.tex`**. Everything under "pending" is staged in this folder and
gets applied to the paper in one go at the end. After applying, run
`python paper/fact_check.py` (must print 0 FAIL, including the "no mention of ..." checks) and then
`python paper/finalize.py`.

## A. Already in paper/main.tex (earlier, approved work)

| Item | What is in main.tex | Labels |
|---|---|---|
| 7 | Algorithm 2 (fitness: system goals + stability margins), Algorithm 3 (Nash / knee selection), and the sentence introducing them | `alg:evaluate`, `alg:select` |
| 10 | Subsection "Encoding and evolutionary parameters" + parameter table | `sec:encoding`, `tab:evo` |
| 9 | Provider statistics paragraph + table in the Data section; `\input{tables/tab_provider_stats.tex}`; 4 numbers checked in fact_check.py | `tab:providers` |
| 8 (part) | Bibliography `cui2017pmoea`, `naghiaei2022cpfair`, `xu2023pmmf`; Related Work: 3 sentences on CPFair, P-MMF, PMOEA; Methods compared: a paragraph on the three re-rankers; Evaluation metrics: a paragraph defining 4 new metrics | cites, `\ref{sec:rq6}` |

**Known inconsistency until the end:** the Methods paragraph says "(Section~\ref{sec:rq6})" but
`sec:rq6` does not exist in main.tex yet, so the paper shows "??" there. Applying B1 fixes it.

## B. Pending (staged here, NOT applied)

All numbers in these files are generated from `results/kuairec/stability/ms_*.csv`; the generator
(`stability/stage_ms.py`) stops if any claim in the text no longer holds.

| # | What | File | Where it goes in main.tex |
|---|---|---|---|
| B1 | Results subsection "RQ6" (3 tables) | `rq6_draft.tex` + `tables/tab_ms_outcomes.tex`, `tab_ms_stakeholders.tex`, `tab_ms_significance.tex` | after RQ5, before "Discussion and Limitations". Copy the three tables to `paper/tables/` (finalize.py inlines them) |
| B2 | fact_check lines for every number in B1, B3, B5 (36 distinct checks, all verified against the staged text) | `fact_check_additions.py.txt` | paste into `paper/fact_check.py` `main()`; needs `sm`, `rr_cfg` (see its header) |
| B3 | Sentence on the CPFair sensitivity variant | `other_text_additions.tex` (first block) | "Methods compared", after the re-ranker paragraph |
| B4 | Limitations paragraph for RQ6 | `other_text_additions.tex` (second block) | "Discussion and Limitations" |
| B5 | Replay note (predictor re-trained; max true-NDCG deviation) | `other_text_additions.tex` (third block) | end of "Evaluation metrics" |
| B6 | One sentence each in Abstract / Introduction / Conclusion on the multi-stakeholder comparison | not drafted | after writing items 1-6 |

## C. Things to remember when applying (found while checking)

- **Corrections to earlier chat summaries** (the staged text is right, the chat was not):
  SA-NSGA-II's true-NDCG advantage holds in 10/10 seeds against P-MMF but in **9/10** seeds against
  each of the other baselines (Holm p up to 0.049). The honest-share advantage is 10/10 everywhere.
  It is **not** the best on quality-exposure correlation once the strong-weight CPFair variant is in
  the table (0.285 vs 0.239).
- CPFair at its official weights is within 0.001 of the relevance-only policy on every quality and
  exposure metric (the draft says "within 0.001", not "identical").
- The strong-weight CPFair multiplier (1e5) was fixed in advance from one check and not tuned.
- SA-NSGA-II loses on exposure spread (entropy, top-10% share) to NSGA-II, PMOEA, strong CPFair and
  P-MMF, and is 5-250x slower per round. This is stated in the draft; do not remove it.
- P-MMF's dual-projection step is solved in closed form (verified against the official solver and by
  the optimality conditions, see `stability/test_rerankers.py`). The main-text Methods paragraph (A)
  already says this.
- The baselines do not use the detector. A variant that gives them the flags was not run.

## D. Regenerate the staged files

    python -m stability.compare_ms      # replays + writes results/kuairec/stability/ms_*.csv (~3 min)
    python -m stability.stage_ms        # writes this folder (seconds)

## E. Item 11 (second dataset): investigation, 2026-12-18 (nothing built yet)

Candidate: **KuaiRand-Pure** (Zenodo record 10439422, CC BY-SA 4.0, md5 checked). Downloaded to
`data/kuairand_download/` (tar, 45 MB) and extracted to `data/kuairand/KuaiRand-Pure/data/` (both git-ignored).
Verified on the real files:
- Providers exist: `video_features_basic_pure.csv` has `author_id`. 7,583 videos, 6,510 authors, 5,661 of them with one video.
- True quality is only observed on the *randomly exposed* log: 1,186,059 rows, 27,285 users, 7,583 videos, density 0.57%
  (not dense: no dense sub-block exists). Random slates per user: median 22, mean 43.5; 10,297 users have >= 30.
- Eligibility (KuaiRec rule, >= 3 videos) gives only 131 authors owning 6.4% of videos: too thin.
  With >= 2 videos: 849 authors own 25.3% of videos (255 strategic at 30%): comparable to KuaiRec (256 eligible, 77 strategic).
- Same quality definition r = min(watch_ratio, 2)/2 gives mean 0.068, sd 0.135 (KuaiRec: ~0.4, sd ~0.25).
- Predictor (same MF code, trained on the standard logs, untuned): corr with r on random pairs 0.301 (KuaiRec 0.576);
  true NDCG@10 on slates with >= 30 items: MF 0.412, video-mean-quality rule 0.459, random ranking 0.204.

Proposed design (not decided by the user): each user's candidate list = their randomly exposed videos (quality observed);
users with >= 30 slate items, a random sample of ~1,500-2,000 users; eligibility >= 2 videos; default parameters as for
KuaiRec (delta = 0.5 sd(s_hat), q = 0.5 sd(r), a = 0.8, f = 0.1); same 10 seeds x 50 rounds.
Needs candidate-mask support in `sim.py`, `optim.py`, `loop.py`, `rerankers.py`, `extra_metrics.py`, `listmetrics.py`
(non-candidate videos must never be ranked; normalisation and ideal NDCG over candidates only) plus a new loader.
Open weaknesses to state in the paper: sparse ground truth on slates only; weaker predictor (no better than a popularity rule);
low and flat quality distribution; relaxed eligibility threshold; no calibration / theory check on this dataset.

### E2. Item 11 build status (2026-12-18)

Built (all tested: `python -m pytest stability -q` -> 46 passed):
- `stability/paths.py`: dataset switch. `STABILITY_DATASET=kuairand` (env var) moves cache/results to `data/kuairand/`, `results/kuairand/stability/`. Default = KuaiRec, unchanged paths.
- `stability/data_kuairand.py` loader; `configs/stability_kuairand.yaml` (KuaiRec defaults + data section; eligibility >= 2 videos; 2,000 users with >= 30 slate videos; CPFair topk and PMOEA pool = 30).
- Candidate-slate support (`World.cand`; `sim.minmax_rows(S, mask)`, `sim.scores`), applied in optim, loop, rerankers (P-MMF availability mask; CPFair/PMOEA guards), listmetrics, extra_metrics. With no mask the code path is unchanged (checked: all-True mask == no mask; round 0 of a KuaiRec NSGA-II run reproduces the saved log to 5 decimals).
- `stability/provider_stats.py` is dataset-aware; KuaiRand's table goes to `paper_pending/tables/tab_provider_stats_kuairand.tex` (never to paper/).
- Prepared data: 2,000 users, 7,490 videos, 6,440 providers, 832 eligible (250 strategic per seed), mean slate 85.3 (min 30), corr(s_hat, r) = 0.312.
- 13-method smoke test (2 rounds): no errors; oracle round-0 true NDCG = 1.000; relevance-only 0.412.

Running: full 13 methods x 10 seeds x 50 rounds, `python -m stability.experiment dynamic --config configs/stability_kuairand.yaml` with STABILITY_DATASET=kuairand (resumable: rerun the same command to continue). Estimated 12-15 h wall time; seeds complete in order.

Open: (1) an unexplained small difference when re-running KuaiRec NSGA-II here vs the saved logs after round 0 (weights up to 0.1, true NDCG 1.7e-4 over 3 rounds); a full-seed rerun to size it is queued, not yet run. (2) After the runs: `extra_metrics`, `compare_ms` and a KuaiRand staging script (tables + draft text) still to write. Nothing for item 11 is in main.tex.

## F. Written while the second-dataset runs go (2026-12-19). All staged here, nothing applied to main.tex

**F0. MUST FIX when applying (bug I introduced in the item-9 edit):** `\label{tab:providers}` is defined twice in main.tex
(my provider-statistics table in "Data", ~line 620, and the existing results table, ~line 911). The existing text
"(Table~\ref{tab:providers})" in RQ1 means the results table. Fix: rename the Data table's label to
`tab:provider_stats` and change my sentence "Table~\ref{tab:providers} describes the providers" in the Data subsection
to `Table~\ref{tab:provider_stats}`. Leave the RQ1 reference alone. Check afterwards that no label is defined twice.

| # | Reviewer item | Staged file | State |
|---|---|---|---|
| 1 | Abstract | `abstract_draft.txt` | draft, 233 words including headings, keywords and classification, so the second-dataset sentence may add at most 17 words. Every number reused from the current abstract is already checked by fact_check.py; the new sentences about the re-rankers are checked by the RQ6 additions |
| 2, 4 | Introduction | `intro_outline.md` | outline only (paragraph order, what each must establish, citations that exist); no prose |
| 3 | Abbreviations | `abbreviation_audit.md` (regenerate: `python -m stability.abbrev_audit`) | report: 16 of 20 candidates not defined at first use (NSGA-II, NSGA-III, MOEA/D, NDCG, AUC, MOEA, CPFair, P-MMF, PMOEA, SBX, RQ1-5, FairRec). Also covers my own SBX in the parameter table |
| 5 | Comparison table | `comparison_table_draft.tex` | rows for methods that were run are filled; rows for other literature are `\todo` (fill only after reading the papers). Wider related-work text still to write |
| 6 | Research gaps | `research_gaps_draft.tex` | draft (4 gaps tied to this paper's results and its own related-work text); numbers 0.101 and 0.021-0.030 come from the result files |

When applying: add the new section after Related Work (`sec:gaps`), the table where Related Work ends (`tab:comparison`),
rerun `python paper/fact_check.py` and add checks for 0.101 / 0.021 / 0.030 / 0.51 in the gaps text.


## G. APPLIED to paper/main.tex on 2026-12-19 (the user lifted the "do not edit main.tex" rule)

Backups before applying: `paper_pending/backup/main_before_apply_2026-12-19.tex`, `fact_check_before_apply_2026-12-19.py`,
and the authors' old abstract in `paper_pending/backup/old_abstract.tex`.

Applied: label fix (F0); structured abstract (233 words incl. keywords and classification) + article classification line;
abbreviation definitions at first use (MOEAs, NSGA-II/III, MOEA/D, ESS, SA-NSGA-II, CPFair, P-MMF, PMOEA, NDCG, AUC, SBX, research questions);
comparison table + Research Gaps section (after Related Work); RQ6 subsection with 3 tables (copied to `paper/tables/`);
CPFair-variant sentence, limitations paragraph, replay note. `paper/fact_check.py` extended (RQ6, gaps, abstract length <= 250);
two old checks updated because the structured abstract no longer quotes 0.791 vs 0.745 (RQ2 still does) and my AUC definition changed one phrase.
Checks after applying: fact_check all passed (97 ok lines incl. 9 "no mention of" checks); static checks (on a copy): braces balanced, no
environment mismatches, no undefined references, no duplicate labels, all citations resolve, figures present.
NOT compiled (no TeX here). `paper/finalize.py` was NOT run on the real paper (it inlines tables); run it last.

Still not applied / not done: introduction rewrite (items 2, 4), wider related-work review and the other rows of the comparison table (5),
second-dataset text (11), the one-sentence mentions in Introduction/Conclusion, the 17-word second-dataset sentence in the abstract.

## H. Compile check (2026-12-19)

MiKTeX 25.12 installed per-user via winget (no admin; `%LOCALAPPDATA%\Programs\MiKTeX`), automatic package installation on.
Compiled out-of-tree (`pdflatex -output-directory=<scratch>` from `paper/`), 3 passes: **25 pages, 0 undefined references/citations,
0 multiply defined labels, 0 overfull boxes > 5 pt.** Three pages extend 3-4 pt past the margin (pages 5, 14, 22 at the time): negligible.
Found and fixed by compiling: five tables I had added were wider than the page (comparison table, parameter table, three RQ6 tables);
fixed with `\resizebox{\textwidth}{!}{...}` (and a wrapping column in the parameter table). If a stale build ever shows them overflowing, delete the
build folder's .aux/.out files and rebuild: a first build here had misleading output from stale files.
Not done: `paper/finalize.py` (still last). The 16 red \todo notes are still in the PDF.
Build command: see the PowerShell lines in this session's history; pdflatex path = %LOCALAPPDATA%\Programs\MiKTeX\miktex\bin\x64\pdflatex.exe.

## I. Edits of 2026-12-20 and 2026-12-22 (applied to paper/main.tex)

Backups: `backup/main_before_humanizer_2026-12-20.tex`, `backup/main_before_finish_2026-12-22.tex`.

2026-12-20: humanizer pass (skill `humanizer`, blader/humanizer, run in Claude Code) over the abstract, introduction, related work,
conclusion and AI-use paragraph; 9 small wording edits, listed in `humanizer_edits_2026-12-20.md`. The AI-use paragraph now says the wording was
edited with that skill.

2026-12-22 (asked to finish everything the assistant can do):
- Abstract: one sentence on the second dataset (KuaiRand-Pure, introduced where it first appears) and a few words trimmed elsewhere so the
  abstract + keywords + classification stay within 250 words (249). `abbrev_audit` still lists KuaiRand-Pure as "never defined"; it is a dataset
  name, the abstract now says "a second dataset, KuaiRand-Pure".
- Introduction: exposure defined at first use; one sentence on the second dataset in the findings paragraph (no new numbers); roadmap now
  mentions the Conclusion. The paragraph order of `intro_outline.md` was already met by the existing text, so no further restructuring.
- Comparison table: 3 new rows (creator incentives; reward schemes; strategic classification / performative prediction). Only claims that
  the Related Work text already makes are filled; every other cell is a red `\todo{check in paper}` for the authors to fill after reading the paper.
- Reproducibility: the Discussion now states that round 0 reproduces exactly, later rounds do not (final honest share 0.312 vs 0.455; mean over
  rounds 0.327 vs 0.363, both recomputed from `results/kuairec/repro_check/runs/` and `results/kuairec/stability/runs/`), that the cause is not
  established, and gives the across-seed spread for scale (see section K; the first version said "within the spread", which was too strong for the final share). No cause is suggested.
- Left for the authors, not touched: affiliations (red TODO, title block), confirmation that the authors reviewed the AI-use paragraph (red TODO,
  `sec:ai`), the journal's current AI policy, and the new red table cells above.
- Compile check after the edits: see section J.


## J. Compile check after the 2026-12-22 edits

Out-of-tree builds (fresh folders, 3 passes each, MiKTeX): before `finalize.py`, twice, and after it once (tables inlined). 27 pages each time;
0 undefined references or citations, 0 multiply defined labels, 0 overfull boxes, 0 LaTeX warnings. `paper/finalize.py` ran last: 5 tables inlined,
braces balanced, no environment mismatches, all citations resolve, all figures present; `paper/stability_paper_overleaf.zip` rebuilt (main.tex + 5 figures).
`fact_check.py`: all checks passed (abstract 249 words). 11 red `\todo` notes remain in main.tex (2 for the authors: affiliations and AI-use review;
9 `check in paper` cells in the last three comparison-table rows). Backup before finalize: `backup/main_before_finalize_2026-12-22.tex`.

## K. Verification pass, 2026-12-22

- `abbrev_audit` flags KuaiRand-Pure as "NEVER DEFINED". This is expected: it is a dataset name, not an abbreviation. The abstract introduces it as "a second,
  sparser dataset, KuaiRand-Pure", and the introduction (contribution 5) says what it is and cites it.
- Second-dataset claim checked against `results/kuairand/stability/all_methods_summary.csv` and `all_methods_significance.csv`: SA-NSGA-II final honest share 0.714;
  NSGA-II 0.147, NSGA-III 0.154, MOEA/D 0.137, relevance-only 0.102, CPFair 0.102, CPFair strong 0.092, P-MMF 0.079, PMOEA 0.087 (all 10 seeds, Holm p = 0.023).
  The fixed-penalty baseline is higher (0.916) and the paper says so.
- Reproducibility spread: from the 10 saved KuaiRec seeds of SA-NSGA-II (`results/kuairec/stability/runs/nsga2_stability_seed0..9.csv`): final honest share sd 0.127
  (range 0.156-0.584, median pairwise difference 0.130); mean over rounds sd 0.064. The re-run differs by 0.143 (final) and 0.036 (mean), so "within the spread"
  was too strong for the final share; the sentence now gives these numbers instead. Caveat: the re-run is the same seed, so this is only a scale comparison.
- Abstract word counts (fact_check method): 250 with keywords and classification; 230 for the abstract text with its four section labels; 224 without the labels.
  The 250 limit comes from the reviewers' comment (quoted in `response_to_reviewers.md`); no journal author guidelines are saved in the repo.

