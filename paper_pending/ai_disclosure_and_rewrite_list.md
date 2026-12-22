# AI-assistance policy: what it means for this paper (read before submitting)

**Which journal?** Not stated anywhere in the repository. The reviewers' abstract format (Purpose; Design/methodology/approach;
Findings; Originality; optional limitations / practical / social implications; "article classification") is Emerald Publishing's house
style, so this file assumes an Emerald journal. **Confirm the journal and read its current author guidelines before relying on this.**

## What Emerald's published policy says (found 2026-12-19; re-check the live pages)

Sources: https://www.emeraldgrouppublishing.com/publish-with-us/ethics-integrity/research-publishing-ethics and the journal's own author guidelines.

- Any use of AI tools, including large language models, to create, develop or generate part of a publication must be flagged "clearly and
  transparently ... within the Methods and Acknowledgements", describing the content created or modified and naming the tool and its version.
- **Copywriting any part of a submission with a generative AI tool is not permitted, "including the generation of the abstract or the literature review".**
- Copy-editing the authors' own existing text (language and grammar) with generative AI is permitted.
- Using generative AI to aid analysis is permitted if declared. Generating, manipulating or reporting research data and results with it is not.
- AI tools cannot be authors; the authors remain accountable for the work.

## The problem

Much of the new prose in `paper/main.tex` was drafted by the AI assistant (Claude, via Claude Code). If the target is Emerald, **drafted text must be
written by the authors instead**. The safest reading is that all prose the assistant drafted is replaced by the authors' own wording. The assistant
can keep doing what the policy allows if declared: code, experiments, statistics, tests, and checking that every number in the text matches the result files.

| Line in main.tex (2026-12-19) | Passage | Action if Emerald |
|---|---|---|
| 48 | Structured abstract (replaced the authors' abstract; the authors' old one is in `paper_pending/backup/old_abstract.tex`) | **Authors rewrite.** Keep the 250-word limit; `fact_check.py` checks it. |
| 73 | Definitions of abbreviations in the introduction and body (short insertions) | Authors re-enter in their own words (very small). |
| 141 | Related Work: sentences on CPFair, P-MMF, PMOEA | **Authors rewrite** (literature review). |
| 177 | Comparison table and its lead-in sentence | Authors check each cell against the papers and rewrite the sentence. |
| 207 | Research Gaps section | **Authors rewrite** (literature review). |
| 533, 607 | Encoding and parameters subsection; Algorithms 2 and 3 with lead-in text | Authors rewrite the prose; the pseudocode and numbers come from the code. |
| 665 | Provider-statistics paragraph | Authors rewrite; numbers come from `provider_stats.json`. |
| 772, 837, 854 | Methods text on the re-rankers, new metrics, replay note | Authors rewrite. |
| 1166 | RQ6 results subsection | Authors rewrite; tables and numbers are generated from the result files. |
| 1309 | Limitations paragraph for RQ6 | Authors rewrite. |

Not yet written, and which should be the authors' own text: the introduction (items 2 and 4; an outline is in `intro_outline.md`), the wider
related-work review (item 5), and the second-dataset text (item 11).

What stays valid after the rewrite: every number in those passages is produced from the result files and checked by `paper/fact_check.py`.
After rewriting, re-run it and re-add any check whose anchor phrase changed (the checks look for exact phrases).

## Draft disclosure (adjust to what is true at submission; the authors must edit it)

Place it in the Methods section (where the experimental setup is described) and in the Acknowledgements. Remove any sentence that is no longer true.

> **Use of generative AI.** Generative AI was used in this work as follows. Claude Code (Anthropic), using the Claude Sonnet 5.5 model, was used
> to write and test analysis code (the implementation of the compared re-ranking methods, the second-dataset data pipeline, the statistical
> tests and the table-generation scripts), to run the experiments, and to check that the numbers reported in the manuscript match the result
> files. [If true at submission: It also produced first drafts of some passages (list them), which the authors then rewrote.] The research design,
> the theory, the interpretation of the results and all text in the final manuscript are the authors' own, and the authors take full
> responsibility for the content.

(The last sentence is only acceptable if the authors really did write all final text. Do not submit it otherwise.)
