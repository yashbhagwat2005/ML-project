# OMNI-BAR — Multi-Stakeholder Recommendation System

### A complete, stage-by-stage technical specification

This document describes the OMNI-BAR pipeline exactly as implemented in this repository. Every
formula below is transcribed from the source, with a file/line pointer so any claim can be
verified. Where the implementation deviates from the idealised description, that is stated
explicitly in a **Caveat** block — those are the places that matter most if you are writing this
up as a paper, because they are the things a reviewer will find.

**Entry point:** [main.py](main.py) → `main()` → `run_dataset()` per dataset.

---

## Table of Contents

0. [Notation](#0-notation)
1. [Bird's-eye view of the pipeline](#1-birds-eye-view-of-the-pipeline)
2. [Stage 0 — Datasets and what each one is for](#2-stage-0--datasets-and-what-each-one-is-for)
3. [Stage 1 — The canonical train/test split](#3-stage-1--the-canonical-traintest-split)
4. [Stage 2 — NCF (NeuMF) accuracy engine](#4-stage-2--ncf-neumf-accuracy-engine)
5. [Stage 3 — Candidate selection (the "pure signal")](#5-stage-3--candidate-selection-the-pure-signal)
6. [Stage 4 — Weighted roulette variant generation](#6-stage-4--weighted-roulette-variant-generation)
7. [Stage 5 — The PSNR sweet-spot filter](#7-stage-5--the-psnr-sweet-spot-filter)
8. [Stage 6 — Objective function I: DOPM](#8-stage-6--objective-function-i-dopm)
9. [Stage 7 — Objective function II: Serendipity](#9-stage-7--objective-function-ii-serendipity)
10. [Stage 8 — Objective function III: Fairness](#10-stage-8--objective-function-iii-fairness)
11. [Stage 9 — Why these three objectives conflict](#11-stage-9--why-these-three-objectives-conflict)
12. [Stage 10 — NSGA-II evolutionary search](#12-stage-10--nsga-ii-evolutionary-search)
13. [Stage 11 — Compromise selection from the Pareto front](#13-stage-11--compromise-selection-from-the-pareto-front)
14. [Stage 12 — Post-processing and final recommendation](#14-stage-12--post-processing-and-final-recommendation)
15. [Complete hyperparameter reference](#15-complete-hyperparameter-reference)
16. [Computational complexity](#16-computational-complexity)
17. [Worked end-to-end trace for a single user](#17-worked-end-to-end-trace-for-a-single-user)
18. [Known limitations and threats to validity](#18-known-limitations-and-threats-to-validity)

---

## 0. Notation

| Symbol | Meaning |
|---|---|
| $U$ | set of users, $\lvert U\rvert$ its size |
| $M$ | set of items (movies), $\lvert M\rvert$ its size |
| $G$ | set of genres, $\lvert G\rvert$ its size |
| $u$ | a single user |
| $i, j$ | single items |
| $g$ | a single genre |
| $H_u$ | user $u$'s interaction history (**train split only**, idx-space) |
| $\hat r_{u,i}$ | NCF predicted score for pair $(u,i)$, in $(0,1)$ |
| $\hat{\mathbf R}$ | full score matrix, shape $\lvert U\rvert \times \lvert M\rvert$ |
| $P_u$ | candidate pool for user $u$ (top-$K$ unseen items), $K=200$ |
| $C$ | a candidate recommendation list (a *chromosome*), $\lvert C\rvert = N = 30$ |
| $G_i$ | genre set of item $i$ |
| $A_i$ | audience set of item $i$ (users who rated it) |
| $\mathrm{pop}_i$ | popularity of item $i$ = number of ratings it received |
| $\mathbf v_i$ | 384-d BERT embedding of item $i$ |
| $\mathbf p_u$ | user preference embedding vector |
| $N$ | recommendation list length, 30 |

Two distinct quantities are both called "novelty" in the codebase. They are **not** the same:

- **Genre novelty** (DOPM, §8) — personal, per-(user, genre): how *under-consumed* a genre is for this specific user.
- **Popularity novelty** (Serendipity, §9.4) — global, per-item: how far from the head of the popularity distribution an item sits.

Keep them separate in any write-up.

---

## 1. Bird's-eye view of the pipeline

```
                    ┌──────────────────────────────────────────────┐
                    │  ml-100k / ml-1m ratings + item metadata     │
                    │  aclImdb 50k reviews  +  ml-latest-small     │
                    └───────────────────┬──────────────────────────┘
                                        │
                    ┌───────────────────▼──────────────────────────┐
   STAGE 1          │  Canonical split (80/20 or 75/25, seed 42)   │
                    │  H_u := train-only history                   │
                    │  GT_u := held-out items with rating >= 4     │
                    └───────────────────┬──────────────────────────┘
                                        │
                    ┌───────────────────▼──────────────────────────┐
   STAGE 2          │  NeuMF: GMF ⊙ + MLP tower → sigmoid          │
                    │  BCE, Adam(1e-3), 20 epochs, 4 negs/pos      │
                    │  output: R_hat  (|U| x |M|)                  │
                    └───────────────────┬──────────────────────────┘
                                        │   per user u
                    ┌───────────────────▼──────────────────────────┐
   STAGE 3          │  Mask seen items → top-200 unseen by score   │
                    │  = candidate pool P_u  (sorted desc)         │
                    └───────────────────┬──────────────────────────┘
                                        │
                    ┌───────────────────▼──────────────────────────┐
   STAGE 4          │  Weighted roulette over top-50 of P_u        │
                    │  1000 variant lists of length 30             │
                    └───────────────────┬──────────────────────────┘
                                        │
                    ┌───────────────────▼──────────────────────────┐
   STAGE 5          │  PSNR vs. the pure NCF top-30                │
                    │  keep variants in [P10, P90] of PSNR distr.  │
                    │  → seed population P_0                       │
                    └───────────────────┬──────────────────────────┘
                                        │
        ┌───────────────────────────────▼──────────────────────────┐
        │             STAGE 6: NSGA-II  (50 pop x 200 gen)         │
        │                                                          │
        │   evaluate every chromosome C on 3 objectives:           │
        │     f1 = -mean DOPM(u,i)         [§8]                    │
        │     f2 = -mean Serendipity(u,i)  [§9]                    │
        │     f3 = -Fairness(C)            [§10]                   │
        │                                                          │
        │   operators: OX crossover(0.9) │ replacement mut(1/30)   │
        │              score-sort repair │ duplicate elimination   │
        │   survival: non-dominated sort + crowding distance       │
        └───────────────────────────────┬──────────────────────────┘
                                        │
                    ┌───────────────────▼──────────────────────────┐
   STAGE 7          │  Pareto front → min-max normalise →          │
                    │  pick argmin L2 distance to ideal point      │
                    └───────────────────┬──────────────────────────┘
                                        │
                    ┌───────────────────▼──────────────────────────┐
   STAGE 8          │  Dedup, backfill to 30 from pool, idx→id     │
                    │  → final ranked recommendation list          │
                    └──────────────────────────────────────────────┘
```

The single most important structural fact: **NSGA-II runs independently, from scratch, for every
evaluation user.** There is no shared population, no global optimisation. OMNI-BAR solves
$\lvert U_{\text{eval}}\rvert$ separate 3-objective combinatorial problems. That is why the
per-user cost matters so much (§16).

---

## 2. Stage 0 — Datasets and what each one is for

Four datasets are downloaded by [download_datasets.py](download_datasets.py). They play very
different roles, and conflating them is a common source of confusion.

### 2.1 MovieLens-100K — primary benchmark

| Property | Value |
|---|---|
| File | `data/ml-100k/u.data`, tab-separated |
| Ratings | 100,000 |
| Users | 943 |
| Items | 1,682 |
| Rating scale | 1–5 integer |
| Sparsity | ~93.7% |
| Item metadata | `u.item`, pipe-separated, **19 one-hot genre columns** |
| User metadata | `u.user` — age, gender, occupation, zip |
| Hold-out fraction | **0.20** ([main.py:84](main.py#L84)) |

The 19 canonical genres are hard-coded at [data_loader.py:20-25](data_loader.py#L20-L25):
`unknown, Action, Adventure, Animation, Children, Comedy, Crime, Documentary, Drama, Fantasy,
Film-Noir, Horror, Musical, Mystery, Romance, Sci-Fi, Thriller, War, Western`.

`load_items()` collapses the one-hot columns into a pipe-separated `genres` string
([data_loader.py:96-99](data_loader.py#L96-L99)) so both datasets expose an identical schema
downstream.

### 2.2 MovieLens-1M — scale-up benchmark

| Property | Value |
|---|---|
| File | `data/ml-1m/ratings.dat`, `::`-separated |
| Ratings | 1,000,209 |
| Users | 6,040 |
| Items | 3,706 rated (3,883 listed in `movies.dat`) |
| Hold-out fraction | **0.25** ([main.py:84](main.py#L84)) |

Genres arrive already pipe-separated. The loader *back-fills* the ML-100K one-hot columns
([data_loader.py:122-123](data_loader.py#L122-L123)) purely so downstream code referencing
`GENRE_COLS` does not break. Release year is regex-extracted from the title suffix `(YYYY)`
([data_loader.py:61-66](data_loader.py#L61-L66)).

> **Why two datasets?** ML-100K is small enough that the $O(\lvert U_{\text{eval}}\rvert \cdot
> \text{pop} \cdot \text{gen})$ NSGA-II cost is tractable end-to-end; ML-1M demonstrates the
> method does not depend on a toy-sized catalogue. The different hold-out fractions (20% vs 25%)
> follow the source paper's protocol.

### 2.3 aclImdb — the serendipity text corpus

`data/aclImdb/{train,test}/{pos,neg}/*.txt` — the Stanford Large Movie Review Dataset, 50,000
labelled reviews. This is **not** a recommendation dataset. Its sole role is to supply *natural
language descriptions of movie content* that BERT can embed, so that "semantic distance between
two movies" means something richer than genre-tag overlap.

Each review filename encodes `{index}_{star_rating}.txt`, and `urls_{pos,neg}.txt` gives the IMDb
URL per index, from which the `tt#######` ID is extracted by regex
([dataset_linker.py:198-213](dataset_linker.py#L198-L213)).

### 2.4 ml-latest-small — the ID bridge

MovieLens-100K does not ship IMDb IDs in a usable form. `ml-latest-small` ships `links.csv`
(`movieId → imdbId`) and `movies.csv` (`movieId → title`). The linker joins
`ML-100K title → ml-latest-small title → imdbId → aclImdb reviews`.

**The four-pass title matching cascade** ([dataset_linker.py:100-163](dataset_linker.py#L100-L163)),
applied to progressively-shrinking sets of unmatched items:

1. **Exact** `(normalised_title, year)` match.
2. **Substring** `(normalised_title ⊂ candidate or candidate ⊂ normalised_title, same year)` — handles subtitle drift.
3. **Exact normalised title, ignoring year** — handles release-year disagreement between sources.
4. **Substring, ignoring year**, only for titles longer than 4 characters — highest-recall fallback, guarded against short-title false positives.

Title normalisation ([dataset_linker.py:85-95](dataset_linker.py#L85-L95)) lowercases, strips the
trailing `(YYYY)`, replaces `&`→`and`, removes trailing article fragments (`, The`, `, A`, …),
strips non-alphanumerics, and applies two hard-coded aliases (`se7en`→`seven`, `twelve`→`12`).

The resulting map is cached to `data/movielens_imdb_mapping.json`.

> **Caveat — the linker is ML-100K only.** `SerendipityModel` checks
> `use_reviews = (self.dataset == "ml-100k")` at
> [serendipity.py:95](serendipity.py#L95). For ML-1M every item silently falls back to the
> synthetic sentence `"{title} is a {genres} movie."`. This means **the semantic-distance
> component of serendipity is materially weaker on ML-1M** — it degenerates towards a
> title-and-genre embedding rather than a content embedding. Any cross-dataset claim about
> serendipity must acknowledge this.

---

## 3. Stage 1 — The canonical train/test split

[main.py:137-203](main.py#L137-L203), `build_canonical_split()`.

The design goal is that OMNI-BAR and all 11 baselines see **byte-identical** training data, so that
performance differences are attributable to the algorithm and not to the split.

### 3.1 The split itself

```python
train_df, holdout_df = train_test_split(ratings_df, test_size=test_frac, random_state=42)
```

A **uniformly random split over individual ratings** — not leave-one-out, not temporal.

> **Caveat.** A random rating-level split is not a temporal split. Some train interactions occur
> *after* some test interactions in wall-clock time, so the protocol measures "can the model fill
> in missing cells of the matrix", not "can the model predict the future". This is the standard
> protocol for this class of paper, but it should be named as such rather than described as
> next-item prediction.

### 3.2 Three derived structures

**(a) Train-only history** — [main.py:157-164](main.py#L157-L164)

```python
data.user_history = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
```

This **overwrites** the full history that `MovieLensData.__init__` originally built. The overwrite
is load-bearing: `get_pure_signal()` masks out everything in `user_history`, so if the full
history were left in place, every held-out relevant item would be masked out of the candidate
pool and recall would be identically zero.

**(b) Ground truth** — [main.py:166-174](main.py#L166-L174)

$$\mathrm{GT}_u = \{\, i \;:\; (u,i) \in \text{holdout} \;\wedge\; r_{u,i} \ge 4 \,\}$$

Only ratings of **4 or 5** count as relevant. A held-out 1–3 star rating is neither a positive nor
a penalty — it is simply absent from ground truth.

**(c) Evaluation users** — [main.py:176-179](main.py#L176-L179)

$$U_{\text{eval}} = \{\, u \;:\; \mathrm{GT}_u \neq \emptyset \,\}$$

Users with no relevant held-out item are dropped, since precision/recall are undefined for them.
`EVAL_USER_LIMIT` truncates this list for fast runs.

### 3.3 Rebuilding the NCF training tensors

[main.py:182](main.py#L182) → [data_loader.py:230-243](data_loader.py#L230-L243)

```python
data.set_canonical_split(train_df[["user_idx","item_idx","rating"]])
```

This carves a further **90/10** split out of the train positives for NCF early-stopping validation,
then attaches negative samples to each side. Critically, the NCF never observes a hold-out
positive as a positive.

**Negative sampling** ([data_loader.py:209-227](data_loader.py#L209-L227)): for every positive
$(u,i)$, draw `NEG_SAMPLES = 4` items uniformly without replacement from
$M \setminus H_u$, label them 0. The positive keeps label 1. So the NCF trains on a
1:4 positive:negative ratio with **implicit-feedback binary labels** — the actual star rating is
discarded at this point and only used later for ground-truth thresholding and the quality term of
fairness.

> **Caveat — mild negative-sampling contamination.** `_add_negatives` samples from
> `M \ self.user_history`, and by the time it runs, `self.user_history` has already been replaced
> with the *train-only* history ([main.py:164](main.py#L164) precedes
> [main.py:182](main.py#L182)). Consequently a user's held-out relevant items are eligible to be
> drawn as negatives. This does not leak test labels *into* the model — it pushes the model
> *away* from the correct answer, so it is a pessimistic bias, not an optimistic one. It applies
> equally to every model on the shared split. Worth one sentence in a limitations section.

---

## 4. Stage 2 — NCF (NeuMF) accuracy engine

[ncf_model.py](ncf_model.py), [ncf_trainer.py](ncf_trainer.py), [ncf_inference.py](ncf_inference.py).

OMNI-BAR is **not** an end-to-end learned model. It is a *re-ranking / list-construction* layer that
sits on top of a frozen accuracy model. NeuMF supplies the single scalar $\hat r_{u,i}$ that every
downstream objective consumes.

### 4.1 Architecture

Neural Matrix Factorisation (He et al., WWW 2017) — two parallel branches fused at the head.

**Branch 1 — GMF (Generalised Matrix Factorisation).** Learns *linear, multiplicative* interaction:

$$\phi^{\text{GMF}}_{u,i} = \mathbf e^{\text{GMF}}_u \odot \mathbf e^{\text{GMF}}_i \in \mathbb R^{32}$$

where $\odot$ is the element-wise (Hadamard) product. If you were to sum this vector you would
recover classical matrix factorisation; keeping it as a vector lets the fusion layer learn a
*weighted* inner product instead of an unweighted one.

**Branch 2 — MLP.** Learns *non-linear* interaction, from separate embedding tables:

$$
\begin{aligned}
\mathbf z_0 &= [\,\mathbf e^{\text{MLP}}_u \,\Vert\, \mathbf e^{\text{MLP}}_i\,] \in \mathbb R^{64}\\
\mathbf z_1 &= \mathrm{Drop}_{0.2}(\mathrm{ReLU}(\mathbf W_1 \mathbf z_0 + \mathbf b_1)) \in \mathbb R^{64}\\
\mathbf z_2 &= \mathrm{Drop}_{0.2}(\mathrm{ReLU}(\mathbf W_2 \mathbf z_1 + \mathbf b_2)) \in \mathbb R^{32}\\
\phi^{\text{MLP}}_{u,i} = \mathbf z_3 &= \mathrm{Drop}_{0.2}(\mathrm{ReLU}(\mathbf W_3 \mathbf z_2 + \mathbf b_3)) \in \mathbb R^{16}
\end{aligned}
$$

**Fusion head:**

$$\hat r_{u,i} = \sigma\!\left(\mathbf w^\top [\,\phi^{\text{GMF}}_{u,i} \,\Vert\, \phi^{\text{MLP}}_{u,i}\,] + b\right), \qquad \mathbf w \in \mathbb R^{48}$$

**Why two separate embedding tables?** Because the two branches want different geometry. GMF wants
embeddings whose coordinate-wise products are meaningful; the MLP wants embeddings that are useful
after concatenation and non-linear mixing. Sharing one table forces a compromise and empirically
under-performs — this is the central architectural argument of the NeuMF paper.

**Why does the sigmoid matter for OMNI-BAR specifically?** Because it bounds $\hat r \in (0,1)$, which
is precisely what makes `MAX_VAL = 1.0` the correct peak value in the PSNR computation (§7). If
the head emitted unbounded logits, the PSNR filter's dynamic range would be undefined.

### 4.2 Initialisation

[ncf_model.py:32-38](ncf_model.py#L32-L38)

- Embeddings: $\mathcal N(0, 0.01^2)$ — deliberately near-zero, so the model starts close to a
  uniform-preference prior and the multiplicative GMF branch does not explode early.
- Linear weights: Xavier-uniform; biases: zero.

### 4.3 Training

| Setting | Value | Source |
|---|---|---|
| Loss | Binary cross-entropy | [ncf_trainer.py:65](ncf_trainer.py#L65) |
| Optimiser | Adam | [ncf_trainer.py:64](ncf_trainer.py#L64) |
| Learning rate | $10^{-3}$ | [ncf_trainer.py:10](ncf_trainer.py#L10) |
| Epochs | 20 | [ncf_trainer.py:9](ncf_trainer.py#L9) |
| Batch size | 256 | [data_loader.py:11](data_loader.py#L11) |
| Embedding dim | 32 | [ncf_model.py:4](ncf_model.py#L4) |
| MLP layers | [64, 32, 16] | [ncf_model.py:5](ncf_model.py#L5) |
| Dropout | 0.2 | [ncf_model.py:6](ncf_model.py#L6) |
| Checkpointing | best validation loss | [ncf_trainer.py:79-82](ncf_trainer.py#L79-L82) |
| Seed | 42 | [ncf_trainer.py:11](ncf_trainer.py#L11) |

$$\mathcal L = -\frac{1}{|\mathcal D|}\sum_{(u,i,y)\in\mathcal D}\Big[y\log \hat r_{u,i} + (1-y)\log(1-\hat r_{u,i})\Big]$$

Checkpoints are cached per dataset (`saved_model/ncf_model.pt`,
`saved_model/ncf_model_ml-1m.pt`) and reused across runs — [main.py:385-391](main.py#L385-L391).
This is why re-running the study does not retrain.

**Parameter count for ML-100K** (943 users, 1682 items):

| Component | Count |
|---|---|
| GMF user emb | 943 × 32 = 30,176 |
| GMF item emb | 1682 × 32 = 53,824 |
| MLP user emb | 943 × 32 = 30,176 |
| MLP item emb | 1682 × 32 = 53,824 |
| MLP layer 1 | 64×64 + 64 = 4,160 |
| MLP layer 2 | 64×32 + 32 = 2,080 |
| MLP layer 3 | 32×16 + 16 = 528 |
| Fusion head | 48 + 1 = 49 |
| **Total** | **174,817** |

### 4.4 Materialising $\hat{\mathbf R}$

[main.py:116-130](main.py#L116-L130), `generate_full_r_hat()`.

The full $\lvert U\rvert \times \lvert M\rvert$ matrix is computed **once** in flat batches of
65,536 pairs, with `user = flat_idx // n_items`, `item = flat_idx % n_items`, and stored as
`float32`. For ML-1M this is $6040 \times 3706 \approx 22.4$M floats ≈ 90 MB — comfortable in RAM,
and it converts every later score lookup into an $O(1)$ array read. Given that NSGA-II performs on
the order of $10^6$ score lookups *per user*, pre-materialisation is not an optimisation, it is a
feasibility requirement.

---

## 5. Stage 3 — Candidate selection (the "pure signal")

[ncf_inference.py:25-52](ncf_inference.py#L25-L52), `get_pure_signal()`.
Called from [main.py:264-266](main.py#L264-L266).

### 5.1 The procedure

Given user $u$'s row $\hat{\mathbf R}_u$ and their train history $H_u$:

1. **Mask seen items.** `unseen_mask[list(user_history)] = False`. Recommending something the user
   already rated in train is definitionally useless.
2. **Top-$K$ selection.** `np.argpartition(unseen_scores, -K)[-K:]` with $K = 200$. Argpartition is
   $O(n)$ rather than the $O(n\log n)$ of a full sort — it only guarantees the top-$K$ are in the
   last $K$ slots, unordered.
3. **Stable descending sort of those $K$.** `np.argsort(-scores, kind="mergesort")`. Mergesort is
   specified deliberately: it is stable, so score ties break by original item index, which makes
   the pool **deterministic** across runs and platforms. That determinism is what makes the whole
   pipeline reproducible.
4. Return `{item_indices: [...], scores: [...]}`, both sorted descending.

So:

$$P_u = \operatorname*{arg\,top-200}_{\;i \,\in\, M \setminus H_u} \hat r_{u,i}, \qquad \text{ordered so that } \hat r_{u,P_u[0]} \ge \hat r_{u,P_u[1]} \ge \cdots$$

### 5.2 Why 200, and why a pool at all?

This is the **accuracy floor** of the entire system, and it is the key design decision that lets
OMNI-BAR optimise aggressively for diversity/serendipity/fairness without collapsing accuracy.

- The search space of OMNI-BAR is $\binom{200}{30} \approx 4.5 \times 10^{35}$ — enormous, so there is
  ample room for the GA to find genuinely different lists.
- But **every** item in that space is already in the user's NCF top-200. The worst possible list
  OMNI-BAR can emit is still drawn entirely from items the accuracy model ranked in the top ~12% (for
  ML-100K) of the catalogue. Serendipity and fairness therefore cannot drag the list into
  irrelevance — they can only *rearrange which* of the plausible items get shown.
- Compare with the alternative of searching over all $\lvert M\rvert$ items: the fairness objective
  (which rewards low-popularity items) and the popularity-novelty term of serendipity would both
  be maximised by recommending 30 items nobody has ever rated. The pool makes that failure mode
  structurally impossible.

Reducing $K$ tightens the accuracy floor and shrinks the search space; increasing it loosens both.
$K$ is exposed as `OMNIBAR_CANDIDATE_POOL` ([main.py:67](main.py#L67)).

### 5.3 Early exits

[main.py:268-275](main.py#L268-L275). If the pool is empty, the user gets an empty list. If
$\lvert P_u\rvert \le N$, the whole pool *is* the answer and optimisation is skipped — there is
nothing to choose between.

---

## 6. Stage 4 — Weighted roulette variant generation

[weighted_roulette.py](weighted_roulette.py), `generate_weighted_roulette_lists()`.
Called from [main.py:282-290](main.py#L282-L290).

### 6.1 Motivation

NSGA-II needs an initial population $P_0$. Three options:

| Option | Problem |
|---|---|
| Random 30-subsets of the pool | Ignores the NCF signal; the GA wastes most of its generation budget rediscovering that high-scoring items are good. |
| 50 copies of the NCF top-30 | Zero diversity. Crossover between identical parents produces identical children; only mutation explores, and slowly. |
| **Score-proportional stochastic sampling** | Every seed is *plausible* (drawn with probability ∝ NCF score) yet *different*. ✓ |

Weighted roulette is option 3. It is fitness-proportionate selection in the classical GA sense,
with the NCF score playing the role of fitness.

### 6.2 The algorithm

**Step 1 — restrict to a sub-pool.** With `pool_size = 50` ([main.py:70](main.py#L70)), only the
50 highest-scoring items of $P_u$ retain non-zero probability; all others are zeroed
([weighted_roulette.py:48-56](weighted_roulette.py#L48-L56)).

$$\tilde P_u = \text{top-50 of } P_u$$

**Step 2 — normalise into a probability distribution:**

$$p_i = \frac{\hat r_{u,i}}{\displaystyle\sum_{j \in \tilde P_u} \hat r_{u,j}}, \qquad i \in \tilde P_u$$

Implemented with a double normalisation ([weighted_roulette.py:63-66](weighted_roulette.py#L63-L66))
— divide by the sum, cast to `float64`, divide by the sum again — because `np.random.choice`
rejects probability vectors that do not sum to exactly 1.0 in floating point, and a single
normalisation in `float32` can leave a residual of ~$10^{-7}$.

**Step 3 — sample.** For each of `variations = 1000` repetitions:

```python
sampled = np.random.choice(len(movies), size=30, replace=False, p=probabilities)
```

**Step 4 — re-sort by score descending** ([weighted_roulette.py:83-85](weighted_roulette.py#L83-L85)).
This canonicalises the variant, which matters for the PSNR comparison in §7: PSNR compares the
$k$-th score of the original against the $k$-th score of the variant, so both must be in the same
order convention or the metric would measure permutation noise rather than content difference.

Additionally, `valid_scores = np.where(unseen_mask & (scores > 0), scores, 0.0)` guards against
negative scores breaking the probability computation — vacuous here since sigmoid output is
always positive, but it makes the function safe for non-sigmoid scorers.

### 6.3 Why 30-of-50?

With $N = 30$ drawn without replacement from 50 items, each variant retains **at least 10 of the
NCF top-30** by pigeonhole (30 draws from 50, of which 30 are top-30 items ⟹ at most 20 can come
from ranks 31–50). Empirically the overlap is much higher because probability mass concentrates at
the top. So the variants are perturbations of the NCF list, not replacements for it — exactly the
regime where the PSNR filter's notion of "controlled noise" is meaningful.

The number of distinct reachable variants is bounded by $\binom{50}{30} \approx 4.7\times10^{13}$,
so 1000 draws sample it extremely sparsely; duplicates are effectively impossible.

> **Caveat — sampling without replacement distorts the marginals.** NumPy implements
> `choice(replace=False, p=...)` by successive draws with renormalisation. The marginal
> probability that item $i$ appears somewhere in the sample is therefore **not** $30 p_i$, and
> there is no closed form for it (this is the Wallenius non-central hypergeometric problem). In
> practice the ordering of marginals is preserved — higher-scored items really do appear more
> often — which is all the seeding step requires. But do not claim exact proportional inclusion
> probabilities in a write-up.

---

## 7. Stage 5 — The PSNR sweet-spot filter

[psnr_filter.py](psnr_filter.py). Called from [main.py:293-300](main.py#L293-L300).

This is the most distinctive component of OMNI-BAR and the one most worth explaining carefully.

### 7.1 The idea

1000 roulette variants have been generated. Their quality is bimodally problematic:

- Some are **near-clones** of the NCF top-30 (roulette happened to draw almost exactly the top
  items). They add no diversity to $P_0$; seeding with them is equivalent to seeding with the NCF
  list.
- Some are **degenerate** (roulette drew heavily from ranks 40–50). They start the GA in a
  low-accuracy region and waste evaluations.
- The useful ones are **in between**: recognisably derived from the NCF list, but perturbed enough
  to give crossover real material to work with.

The classic way to find "in between" is a hand-tuned similarity threshold. OMNI-BAR instead borrows a
signal-processing metric and derives the thresholds *from the data, per user*.

### 7.2 Reframing a recommendation list as a signal

Treat the NCF top-30, ordered by score, as a **reference signal**:

$$\mathbf o = \big(\hat r_{u,\,P_u[0]},\; \hat r_{u,\,P_u[1]},\; \dots,\; \hat r_{u,\,P_u[29]}\big)$$

and a variant list (also score-sorted) as a **received signal**:

$$\mathbf s = \big(\hat r_{u,\,v_0},\; \hat r_{u,\,v_1},\; \dots,\; \hat r_{u,\,v_{29}}\big)$$

The variant is then literally "the original transmitted through a noisy channel", and the
established metric for how much a signal has been degraded is PSNR.

### 7.3 The formulas

**Mean squared error** ([psnr_filter.py:17](psnr_filter.py#L17)):

$$\mathrm{MSE}(\mathbf o, \mathbf s) = \frac{1}{N}\sum_{k=1}^{N}\big(o_k - s_k\big)^2$$

**Peak signal-to-noise ratio** ([psnr_filter.py:22](psnr_filter.py#L22)):

$$\boxed{\;\mathrm{PSNR}(\mathbf o, \mathbf s) = 10 \cdot \log_{10}\!\left(\frac{\mathrm{MAX}^2}{\mathrm{MSE}(\mathbf o,\mathbf s)}\right) \;\text{dB}\;}$$

with $\mathrm{MAX} = 1.0$ ([main.py:299](main.py#L299)) — justified exactly because the NeuMF head
is a sigmoid, so the peak attainable score is 1.

Interpretation:

- $\mathrm{MSE} \to 0 \Rightarrow \mathrm{PSNR} \to \infty$: the variant is score-identical to the
  original. Explicitly returned as `float('inf')` ([psnr_filter.py:19-20](psnr_filter.py#L19-L20)).
- **High PSNR = high similarity = low diversity.**
- **Low PSNR = high divergence = potential accuracy loss.**

Because the logarithm is monotone decreasing in MSE, PSNR is just a compressed, decibel-scaled
similarity measure. The log compression is what makes percentile statistics over it well-behaved:
raw MSE for these lists spans several orders of magnitude and its distribution is severely
right-skewed, whereas PSNR is roughly symmetric.

### 7.4 Dynamic per-user thresholds

[psnr_filter.py:25-40](psnr_filter.py#L25-L40), `calculate_dynamic_thresholds()`.

Let $\Psi_u = \{\mathrm{PSNR}(\mathbf o, \mathbf s^{(t)})\}_{t=1}^{1000}$, with all infinite values
removed first ([psnr_filter.py:31](psnr_filter.py#L31)) so they cannot corrupt the percentiles.

$$\tau^{\text{low}}_u = \mathrm{Percentile}_{10}(\Psi_u), \qquad \tau^{\text{high}}_u = \mathrm{Percentile}_{90}(\Psi_u)$$

**Acceptance rule** ([psnr_filter.py:85](psnr_filter.py#L85)):

$$P_0^{\text{raw}} = \big\{\, \mathbf s^{(t)} \;:\; \tau^{\text{low}}_u \le \mathrm{PSNR}(\mathbf o, \mathbf s^{(t)}) \le \tau^{\text{high}}_u \,\big\}$$

If every PSNR is infinite, the function degrades gracefully to $[0, \infty)$ — accept everything
([psnr_filter.py:33-34](psnr_filter.py#L33-L34)).

### 7.5 Why percentiles rather than constants — the central argument

A fixed threshold such as "accept PSNR ∈ [25, 40] dB" would be **wrong for most users**, because
the achievable PSNR range depends on the shape of that user's score distribution:

- A user with a **sharply peaked** score profile (say top-30 scores from 0.99 down to 0.97, ranks
  31–50 around 0.96) can only ever produce small MSEs. *All* their variants sit at 45–60 dB. A
  fixed lower bound of 25 dB accepts 100% of them, filtering nothing.
- A user with a **flat/long-tailed** profile (top-30 from 0.85 down to 0.40) produces large MSEs.
  All their variants sit at 12–22 dB. The same fixed bound rejects 100% of them, leaving $P_0$
  empty.

Percentile thresholds are **scale-free and shape-free**. They ask "which variants are typical
*relative to what this user's roulette can produce*", which is the question that actually matters.
By construction the rule retains the central **80%** of each user's variant distribution — roughly
800 of 1000 — trimming the top and bottom deciles. Every user contributes a comparably sized and
comparably positioned seed population, regardless of their score geometry.

The percentiles are exposed as arguments; the pipeline currently passes **10 / 90**
([main.py:297-298](main.py#L297-L298)), widened from an earlier 25/75 setting (see commit
`f0f73e5`). Wider bounds mean a larger, more heterogeneous $P_0$.

### 7.6 Seed assembly

[main.py:302-308](main.py#L302-L308):

```python
initial_variants = [ensure_recommendation_length(v["list"], candidate_pool, rec_size)
                    for v in accepted_variants if v.get("list")]
if not initial_variants:
    initial_variants = [original_ncf_list]
```

Each accepted variant is de-duplicated and back-filled to exactly 30 items from the pool (§14.1).
If the filter accepted nothing — possible only in pathological cases — the pipeline falls back to
the pure NCF top-30, guaranteeing the GA always has a valid starting point.

---

## 8. Stage 6 — Objective function I: DOPM

[dopm.py](dopm.py), class `DOPMRecommender`. Fitted once per dataset at
[main.py:218-219](main.py#L218-L219); evaluated at
[genetic_algorithm.py:155-159](genetic_algorithm.py#L155-L159).

**DOPM = Diversity-Oriented Personalised Metric.** It answers: *does this list respect the user's
accuracy preferences while pushing them toward genres they are currently under-consuming, and
toward genres that are globally scarce?*

### 8.1 Inputs and precomputed matrices

Fitted from `(user_history, movie_genres)` where `movie_genres[i]` is the split genre list of item
$i$ ([main.py:213-216](main.py#L213-L216)).

| Matrix | Shape | Definition | Source |
|---|---|---|---|
| $\mathbf{MG}$ | $\lvert M\rvert \times \lvert G\rvert$ | $\mathbf{MG}_{i,g} = 1$ iff item $i$ has genre $g$ | [dopm.py:55-57](dopm.py#L55-L57) |
| $\mathbf W$ | $\lvert U\rvert \times \lvert M\rvert$ | $\mathbf W_{u,i} = 1$ iff $i \in H_u$ (**train only**) | [dopm.py:67-69](dopm.py#L67-L69) |

Both are `float32` — a deliberate choice for cache density and AVX throughput
([dopm.py:9](dopm.py#L9)).

### 8.2 Equation 1 — Inverse Genre Frequency (IGF)

[dopm.py:75-78](dopm.py#L75-L78)

Let $T_g = \sum_{i \in M}\mathbf{MG}_{i,g}$ = number of catalogue items carrying genre $g$.

$$\boxed{\;\mathrm{IGF}_g = 1 + \ln\!\left(\frac{\lvert M\rvert}{T_g}\right)\;}$$

with the guard $\mathrm{IGF}_g := 1$ whenever $T_g = 0$.

This is **exactly IDF from information retrieval**, transplanted from terms to genres. The analogy
is precise: a genre appearing on almost every item (Drama, on roughly 40% of ML-100K) carries
little information about what makes a recommendation interesting, exactly as the term "the"
carries little information about what a document is about. A genre appearing on 2% of items
(Film-Noir, Documentary) is highly informative.

Numeric behaviour, ML-100K ($\lvert M\rvert = 1682$):

| Genre situation | $T_g$ | $\mathrm{IGF}_g$ |
|---|---|---|
| Ubiquitous (e.g. Drama) | 725 | $1 + \ln(2.32) = 1.84$ |
| Common (e.g. Comedy) | 505 | $1 + \ln(3.33) = 2.20$ |
| Uncommon (e.g. Sci-Fi) | 101 | $1 + \ln(16.7) = 3.81$ |
| Rare (e.g. Film-Noir) | 24 | $1 + \ln(70.1) = 5.25$ |

Note $\mathrm{IGF}_g \ge 1$ always, since $T_g \le \lvert M\rvert$. It is unbounded above as
$T_g \to 1$. **Natural log**, not $\log_2$ or $\log_{10}$ — `np.log`.

### 8.3 Genre fatigue and Equation 2 — personalised genre novelty

[dopm.py:83-89](dopm.py#L83-L89)

Per-user genre counts, computed as a single matrix product:

$$\mathbf N_{u,g} = (\mathbf W \mathbf{MG})_{u,g} = \big\lvert\, \{\, i \in H_u : g \in G_i \,\}\, \big\rvert, \qquad
n_u = \lvert H_u \rvert = \sum_i \mathbf W_{u,i}$$

**Genre fatigue** — the share of user $u$'s consumption devoted to genre $g$:

$$\mathrm{fatigue}_{u,g} = \frac{\mathbf N_{u,g}}{n_u} \quad \in [0,1] \qquad (\text{0 if } n_u = 0)$$

**Genre novelty** — the complement, floored:

$$\boxed{\;\mathrm{nov}_{u,g} = \max\big(\varepsilon,\; 1 - \mathrm{fatigue}_{u,g}\big),\qquad \varepsilon = 0.01\;}$$

The $\varepsilon$ floor ([dopm.py:22](dopm.py#L22)) prevents a total collapse to zero for a user
who has consumed *only* one genre. Without it, such a user's DOPM multiplier for that genre would
be identically 0, the DOPM objective would be 0 for any list containing it, and the GA would
receive no gradient signal to distinguish among such lists. The floor keeps the objective
strictly positive and the search informative.

**Equation 2** — item-level personalised novelty, no IGF factor
([dopm.py:105-121](dopm.py#L105-L121)):

$$\mathrm{Nov}(u,i) = \frac{1}{\lvert G_i\rvert}\sum_{g \in G_i}\mathrm{nov}_{u,g}$$

(This is exposed as `calculate_novelty()` for diagnostics; the objective itself uses the fused
multiplier below.)

### 8.4 Equation 3 — the DOPM score

[dopm.py:91-103](dopm.py#L91-L103) and [dopm.py:123-137](dopm.py#L123-L137)

Combine per-genre novelty with per-genre IGF, then average over the item's genres:

$$\boxed{\;\lambda_{u,i} \;=\; \frac{1}{\lvert G_i\rvert}\sum_{g \in G_i}\; \mathrm{nov}_{u,g}\cdot \mathrm{IGF}_g \;}$$

$$\boxed{\;\mathrm{DOPM}(u,i) \;=\; \hat r_{u,i} \cdot \lambda_{u,i}\;}$$

with $\lambda_{u,i} := 1$ when $\lvert G_i\rvert = 0$ (leaves $\hat r$ untouched), and
$\mathrm{DOPM} := \hat r_{u,i}$ for out-of-vocabulary $(u,i)$
([dopm.py:131-132](dopm.py#L131-L132)).

**The vectorised derivation** — this is worth spelling out because the code looks nothing like the
formula:

$$
\underbrace{\mathbf S = \mathrm{nov} \odot \mathrm{IGF}}_{\lvert U\rvert\times\lvert G\rvert,\ \text{broadcast}}
\;\longrightarrow\;
\underbrace{\boldsymbol\Sigma = \mathbf S\,\mathbf{MG}^\top}_{\lvert U\rvert\times\lvert M\rvert}
\;\longrightarrow\;
\underbrace{\boldsymbol\Lambda = \boldsymbol\Sigma \oslash \mathbf c^\top}_{\lvert U\rvert\times\lvert M\rvert},\quad
c_i = \lvert G_i\rvert
$$

Every $\lambda_{u,i}$ for every user-item pair is materialised in **two BLAS calls**, then the
per-evaluation cost of DOPM is a single array lookup — $O(1)$. This is what makes 200 generations
× 50 individuals × 30 items × $\lvert U_{\text{eval}}\rvert$ DOPM evaluations tractable at all.

### 8.5 The GA objective

[genetic_algorithm.py:154-159](genetic_algorithm.py#L154-L159)

$$f_1(C) = -\frac{1}{\lvert C\rvert}\sum_{i \in C}\mathrm{DOPM}(u,i)$$

(negated because pymoo minimises).

### 8.6 What DOPM actually rewards, and its range

The multiplier $\lambda_{u,i}$ is a **product of two independent scarcity signals**:

| | Personal scarcity ($\mathrm{nov}_{u,g}$) | Global scarcity ($\mathrm{IGF}_g$) |
|---|---|---|
| **High when** | user has consumed little of genre $g$ | few catalogue items carry $g$ |
| **Purpose** | anti-fatigue, breaks the filter bubble | favours informative, non-generic genres |
| **Range** | $[0.01, 1]$ | $[1, \infty)$ |

Because the two multiply, DOPM strongly prefers items in genres that are *both* under-consumed by
this user *and* rare in the catalogue, while the $\hat r_{u,i}$ factor guarantees the item is still
one the accuracy model likes. An item can be highly novel and still score poorly on DOPM if its
predicted rating is low — DOPM is a *modulated accuracy* score, not a pure diversity score.

> **Caveat — DOPM is unbounded.** $\lambda_{u,i}$ can exceed 1 substantially (a rare-genre item a
> user has never touched: $\mathrm{nov}\approx 1$, $\mathrm{IGF}\approx 5$ ⟹ $\lambda\approx 5$).
> Therefore $\mathrm{DOPM} \in (0, \max_g \mathrm{IGF}_g)$, **not** $[0,1]$. It is not directly
> comparable across datasets, since $\mathrm{IGF}$ depends on $\lvert M\rvert$ and the genre
> distribution. When reporting DOPM in a table, either normalise it or state the scale.

---

## 9. Stage 7 — Objective function II: Serendipity

[serendipity.py](serendipity.py), class `SerendipityModel`. Instantiated at
[main.py:221](main.py#L221); evaluated at
[genetic_algorithm.py:162](genetic_algorithm.py#L162).

Serendipity is the classical three-way decomposition — **relevant, yet unexpected, yet not
mainstream** — made concrete with BERT embeddings, behavioural co-watching, and popularity.

$$\text{serendipitous} = \underbrace{\text{relevant}}_{\text{§9.2}} \;\times\; \underbrace{\text{unexpected}}_{\text{§9.3}} \;\times\; \underbrace{\text{non-obvious}}_{\text{§9.4}}$$

All three factors must be non-trivial simultaneously — the product form means any one of them
being near zero kills the score. That is the definitional content of serendipity: a relevant but
predictable item is not serendipitous, and an unexpected but irrelevant item is just noise.

### 9.1 Building block A — the semantic embedding space

[serendipity.py:71-146](serendipity.py#L71-L146)

**Encoder:** `all-MiniLM-L6-v2` (Sentence-Transformers) — 6 transformer layers, **384-dimensional**
output, mean-pooled token representations. Chosen over full BERT-base for speed; the entire
catalogue has to be encoded and then compared all-pairs.

**Per-item text construction:**

- ML-100K, item has linked IMDb reviews: take **up to 3 reviews**
  ([serendipity.py:103](serendipity.py#L103)), preprocess each
  ([serendipity.py:87-91](serendipity.py#L87-L91): strip `<br />` tags, collapse whitespace).
- Otherwise: the synthetic fallback sentence
  `f"{title} is a {genres.replace('|', ', ')} movie."`
  ([serendipity.py:111](serendipity.py#L111)).

**Batch encode then mean-pool** ([serendipity.py:117-128](serendipity.py#L117-L128)). All texts for
all items are flattened into one list, encoded in batches of 64 (so the GPU/CPU sees large
matrices), then regrouped:

$$\mathbf v_i = \frac{1}{\lvert R_i\rvert}\sum_{t \in R_i}\mathrm{BERT}(t) \;\in\; \mathbb R^{384}$$

The resulting matrix $\mathbf E \in \mathbb R^{\lvert M\rvert \times 384}$ is cached to
`data/movie_embeddings.npy` (or `movie_embeddings_ml-1m.npy`), so the transformer runs exactly once
per dataset, ever.

**Why reviews rather than genre tags?** A genre vector says *Sci-Fi, Thriller*. A review says
*"a slow, paranoid meditation on identity, told through unreliable narration"*. Two films can share
genre tags and be tonally opposite; two films can share no genre tag and be near-identical in feel.
Unexpectedness computed on tags alone is a coarse, ~19-dimensional signal; computed on review text
it is a 384-dimensional one. This is the substantive contribution of the aclImdb linkage.

**Precomputed all-pairs distance matrix** ([serendipity.py:133-146](serendipity.py#L133-L146)):

$$\hat{\mathbf v}_i = \frac{\mathbf v_i}{\lVert \mathbf v_i\rVert}, \qquad
\mathbf{Cos} = \hat{\mathbf E}\hat{\mathbf E}^\top, \qquad
\boxed{\;d^{\text{sem}}_{i,j} = \mathrm{clip}\big(1 - \mathbf{Cos}_{i,j},\; 0,\; 1\big)\;}$$

Zero-norm rows are guarded to 1.0 before division. The result is an
$\lvert M\rvert \times \lvert M\rvert$ matrix — 1682² ≈ 2.8M floats for ML-100K (11 MB), 3706² ≈
13.7M for ML-1M (55 MB) — turning every semantic-distance query into an $O(1)$ lookup. Given the GA
issues roughly $\lvert C\rvert \times \lvert H_u\rvert$ such queries per chromosome evaluation, this
is again a feasibility requirement rather than a nicety.

The clip to $[0,1]$ handles the case $\cos < 0$ (which would give distance > 1). Sentence-embedding
cosines are rarely negative in practice, but the clip guarantees the bound that §9.3 relies on.

### 9.2 Building block B — Relevance (Equations 1, 3, 4)

Relevance is a **convex blend of a content signal and a behavioural signal**.

**User preference vector** ([serendipity.py:306-314](serendipity.py#L306-L314)):

$$\mathbf p_u = \frac{1}{\lvert H_u\rvert}\sum_{j \in H_u}\mathbf v_j \;\in\; \mathbb R^{384}$$

the centroid of everything the user has watched, in semantic space. Computed **once per user** in
the `RecommendationListProblem` constructor
([genetic_algorithm.py:131](genetic_algorithm.py#L131)), not per evaluation.

**Content relevance** ([serendipity.py:189-200](serendipity.py#L189-L200)):

$$\mathrm{cos}(u,i) = \frac{\mathbf p_u \cdot \mathbf v_i}{\lVert\mathbf p_u\rVert\,\lVert\mathbf v_i\rVert} \in [-1,1]
\qquad\Longrightarrow\qquad
\widetilde{\mathrm{cos}}(u,i) = \frac{\mathrm{cos}(u,i) + 1}{2} \in [0,1]$$

The affine rescale to $[0,1]$ is what keeps the final product well-behaved — a negative factor
would flip the sign of the whole serendipity score.

**Equation 3 — behavioural reinforcement similarity between two items**
([serendipity.py:151-171](serendipity.py#L151-L171)):

$$\boxed{\;\mathrm{sim}(i,j) = J(A_i, A_j) = \frac{\lvert A_i \cap A_j\rvert}{\lvert A_i \cup A_j\rvert}\;}$$

where $A_i$ is the **audience set** of item $i$ — the set of users who rated it
([serendipity.py:51-69](serendipity.py#L51-L69)). This is pure item-item collaborative filtering:
two films are behaviourally similar if the same people watch both. Memoised in `r_cache` on the
canonical key $(\min(i,j), \max(i,j))$, exploiting symmetry.

**Equation 4 — reinforcement relevance of a candidate to a history**
([serendipity.py:173-183](serendipity.py#L173-L183)):

$$R(u,i) = \frac{1}{\lvert H_u\rvert}\sum_{j \in H_u}\mathrm{sim}(i,j)$$

**Equation 1 — final relevance** ([serendipity.py:204](serendipity.py#L204)):

$$\boxed{\;\mathrm{Rel}(u,i) = (1-\rho)\cdot\widetilde{\mathrm{cos}}(u,i) \;+\; \rho\cdot R(u,i), \qquad \rho = 0.5\;}$$

**Why blend two relevance signals at all?** They fail in complementary ways.

| Signal | Fails when | Because |
|---|---|---|
| Semantic $\widetilde{\cos}$ | reviews are sparse/generic; the fallback sentence is used | content signal degenerates to a genre restatement |
| Behavioural $R$ | the item is long-tail, $\lvert A_i\rvert$ tiny | Jaccard with a small set is near-zero regardless of true affinity |

Long-tail items — precisely the ones serendipity is supposed to surface — are exactly where $R$ is
unreliable. Blending with a content signal that does *not* depend on interaction volume is what
lets a rarely-watched-but-thematically-perfect film still register as relevant. $\rho = 0.5$ weights
them equally. $\mathrm{Rel} \in [0,1]$.

### 9.3 Building block C — Unexpectedness (Equations 5, 6)

[serendipity.py:238-274](serendipity.py#L238-L274)

**Equation 6 — genre Jaccard distance** ([serendipity.py:210-236](serendipity.py#L210-L236)):

$$\boxed{\;d^{\text{jac}}_{i,j} = 1 - \frac{\lvert G_i \cap G_j\rvert}{\lvert G_i \cup G_j\rvert}\;}$$

The literal `"unknown"` tag is stripped from both sets first
([serendipity.py:225-226](serendipity.py#L225-L226)) so that two items both tagged only `unknown`
are not treated as identical; if either set empties out, the distance defaults to the maximum, 1.0.
Memoised in `jac_cache`.

**Recency decay weights** ([serendipity.py:252-255](serendipity.py#L252-L255)):

$$w_k = e^{-\delta k}, \qquad \delta = 0.05$$

computed as `np.exp(-0.05 * np.arange(k))[::-1]` — reversed, so the **last** element of the history
list receives weight $e^{0} = 1$ and earlier ones decay geometrically. Cached per history length.

**Equation 5 — unexpectedness** ([serendipity.py:266-274](serendipity.py#L266-L274)):

$$\boxed{\;\mathrm{Unexp}(u,i) = \frac{\displaystyle\sum_{k}\, w_k \cdot \Big[\alpha\, d^{\text{jac}}_{i,\,j_k} + \beta\, d^{\text{sem}}_{i,\,j_k}\Big]}{\displaystyle\sum_{k} w_k}, \qquad \alpha = \beta = 0.5\;}$$

Empty history ⟹ returns 1.0 (everything is maximally unexpected to a cold user).

**Why two distance types?** They capture orthogonal notions of "different":

- $d^{\text{jac}}$ — *categorical* difference. A Western versus a Musical. Coarse, interpretable,
  always available.
- $d^{\text{sem}}$ — *tonal/thematic* difference. Two Dramas, one a courtroom procedural and one a
  quiet family portrait, are Jaccard-identical but semantically far apart. Fine-grained, but
  dependent on review coverage.

With $\alpha = \beta = 0.5$ and both components in $[0,1]$, the bracket is in $[0,1]$, and since the
weights form a convex combination, $\mathrm{Unexp}(u,i) \in [0,1]$.

> **Caveat — the "recency" weights are not recency weights.** `calculate_unexpectedness` is called
> with `user_history` originating from `list(data.user_history.get(user_idx, set()))`
> ([main.py:318](main.py#L318)) — a **Python set**, whose iteration order is a function of integer
> hash values and insertion history, not of timestamp. The decay weights are therefore applied in
> an order unrelated to when the user actually watched anything. In effect the weighting is an
> arbitrary but *deterministic* (for a fixed history) reweighting of the history, and the objective
> behaves like a slightly non-uniform average rather than a recency-aware one. Fixing this requires
> carrying timestamps through to the history structure and sorting before weighting. **Do not
> claim recency-awareness in a paper without fixing this first.**

### 9.4 Building block D — Popularity novelty (Equation 9)

[serendipity.py:279-289](serendipity.py#L279-L289)

$$\boxed{\;\mathrm{Nov}(i) = 1 - \frac{\mathrm{pop}_i}{\mathrm{pop}_{\max}}\;}$$

where $\mathrm{pop}_i$ = number of ratings item $i$ received and
$\mathrm{pop}_{\max} = \max_j \mathrm{pop}_j$
([data_loader.py:187-191](data_loader.py#L187-L191)).

$\mathrm{Nov} \in [0,1]$. The single most-rated film in the catalogue scores exactly 0; a film with
one rating scores $\approx 1$.

This is the **anti-blockbuster term**. Without it, the relevance and unexpectedness factors could
both be satisfied by a well-known film from an adjacent genre — technically unexpected relative to
this user, but not a discovery in any meaningful sense, because it is a film they would very
plausibly have encountered anyway. Multiplying by $\mathrm{Nov}$ enforces that a serendipitous item
must also be one the user was *unlikely to have found on their own*.

> **Caveat — popularity is computed on the full ratings file.** `item_popularity` is built in
> `MovieLensData.__init__` from the complete `ratings_df`
> ([data_loader.py:187-190](data_loader.py#L187-L190)), *before* the canonical split exists, and is
> never recomputed on train-only data. Popularity statistics therefore include hold-out
> interactions. This is a **mild information leak**: the objective knows the true global popularity
> rather than the train-set estimate. The effect is small (popularity ranks are extremely stable
> under an 80/20 subsample) and it affects the fairness objective's GEP term identically (§10.2),
> but it should be disclosed. The clean fix is to compute `item_popularity` from `train_df` inside
> `build_canonical_split`.

### 9.5 Equation 10 — the serendipity score

[serendipity.py:294-304](serendipity.py#L294-L304)

$$\boxed{\;S(u,i) = \mathrm{Rel}(u,i)\;\cdot\;\log_2\!\big(1 + \mathrm{Unexp}(u,i)\big)\;\cdot\;\mathrm{Nov}(i)\;}$$

**Why $\log_2(1 + \mathrm{Unexp})$ rather than $\mathrm{Unexp}$?**

Since $\mathrm{Unexp} \in [0,1]$, the transform maps $[0,1] \to [0,1]$ — same range, so nothing is
lost — but it is strictly **concave**, with derivative $\frac{1}{(1+x)\ln 2}$ falling from
$1.44$ at $x=0$ to $0.72$ at $x=1$.

| $\mathrm{Unexp}$ | $\log_2(1+\mathrm{Unexp})$ | effective boost |
|---|---|---|
| 0.1 | 0.138 | ×1.38 |
| 0.3 | 0.379 | ×1.26 |
| 0.5 | 0.585 | ×1.17 |
| 0.7 | 0.766 | ×1.09 |
| 1.0 | 1.000 | ×1.00 |

Concretely: the *marginal reward for becoming even more unexpected diminishes*. This matters
because unexpectedness is the one factor an optimiser can trivially max out — items totally
unrelated to the user's history score $\mathrm{Unexp} \approx 1$. Under a linear term, the GA would
push hard toward maximum weirdness. Under log compression, moving from 0.7 to 1.0 buys only a 31%
gain in that factor, whereas the relevance factor it must sacrifice to get there is uncompressed and
linear. **The compression makes the relevance–unexpectedness trade-off resolve in favour of
relevance at the extreme, which is precisely the definition of serendipity as opposed to
randomness.**

Range: $S(u,i) \in [0, 1]$, with the maximum attained only by an item that is simultaneously
maximally relevant, maximally unexpected, and completely unrated — a combination that cannot occur
in practice, which is exactly why this is a hard multi-objective problem.

### 9.6 The GA objective

[genetic_algorithm.py:162-163](genetic_algorithm.py#L162-L163)

$$f_2(C) = -\frac{1}{\lvert C\rvert}\sum_{i \in C} S(u,i)$$

### 9.7 Optimisation summary

Serendipity is by far the most expensive objective, and the class exists mostly to make it
affordable:

| Technique | Effect | Source |
|---|---|---|
| Precomputed $\lvert M\rvert^2$ semantic distance matrix | $O(1)$ per $d^{\text{sem}}$ lookup instead of a 384-d dot product | [serendipity.py:133-146](serendipity.py#L133-L146) |
| `jac_cache` on symmetric key | avoids re-splitting genre strings and re-building sets | [serendipity.py:215-216](serendipity.py#L215-L216) |
| `r_cache` on symmetric key | avoids repeated set intersection/union over audience sets | [serendipity.py:156-157](serendipity.py#L156-L157) |
| `weights_cache` keyed on $\lvert H_u\rvert$ | decay vector built once per distinct history length | [serendipity.py:253-254](serendipity.py#L253-L254) |
| `.npy` embedding cache | BERT runs once per dataset, ever | [serendipity.py:74-77](serendipity.py#L74-L77) |
| $\mathbf p_u$ hoisted to problem construction | one 384-d mean per user, not per evaluation | [genetic_algorithm.py:131](genetic_algorithm.py#L131) |

Even so, the residual $O(\lvert H_u\rvert)$ loop inside `calculate_unexpectedness` and
`calculate_reinforcement_relevance` dominates total runtime (§16).

---

## 10. Stage 8 — Objective function III: Fairness

[fairness.py](fairness.py), class `FairnessObjective`. Fitted at
[main.py:223-224](main.py#L223-L224); evaluated at
[genetic_algorithm.py:166-168](genetic_algorithm.py#L166-L168).

This is the **provider-side / system-side** objective. Objectives 1 and 2 both serve the *consumer*.
Fairness asks a different question: *is this list a healthy allocation of exposure across the
supply side of the marketplace?*

### 10.1 The composite form

$$\boxed{\;F(C) = \frac{1}{\lvert C\rvert}\sum_{i \in C}\ \mathrm{HDB}(i)\ \cdot\ \mathrm{GEP}(i)\ \cdot\ \mathrm{Qual}(i)\;}$$

Three gates, multiplied. An item contributes meaningfully only if it passes all three.

### 10.2 Term 1 — GEP, Global Exposure Penalty

[fairness.py:38-41](fairness.py#L38-L41)

$$\boxed{\;\mathrm{GEP}(i) = \mathrm{clip}\!\left(1 - \frac{\mathrm{pop}_i}{\mathrm{pop}_{\max}},\; 0,\; 1\right)\;}$$

Precomputed for every item at `fit()` time and stored in a dict — $O(1)$ at evaluation.

This directly attacks **popularity bias**, the best-documented pathology of collaborative filtering:
popular items get recommended → get more interactions → look more popular to the model → get
recommended more. GEP inverts the incentive. A blockbuster contributes $\approx 0$ to fairness no
matter how relevant it is; a long-tail item contributes $\approx 1$.

> **Note.** $\mathrm{GEP}(i)$ is *algebraically identical* to the serendipity novelty term
> $\mathrm{Nov}(i)$ of §9.4 — same numerator, same denominator, same source dictionary. They are
> computed in different classes and serve different stakeholders (system-side exposure equity vs.
> consumer-side discovery), but they are **not statistically independent signals**. Objectives 2
> and 3 therefore share a common factor, which partially aligns them and reduces the effective
> dimensionality of the Pareto front. A reviewer will notice this; it is better to name it as a
> deliberate design coupling than to present the three objectives as fully independent. It also
> inherits the full-ratings popularity leak flagged in §9.4.

### 10.3 Term 2 — Quality

[fairness.py:43](fairness.py#L43)

$$\boxed{\;\mathrm{Qual}(i) = \mathrm{clip}\!\left(\frac{\bar r_i}{5.0},\; 0,\; 1\right)\;}$$

where $\bar r_i$ is item $i$'s **mean observed star rating** and 5.0 is the MovieLens scale maximum.
Items with no ratings fall back to the global mean $\bar r$
([fairness.py:36](fairness.py#L36), [fairness.py:88](fairness.py#L88)).

This is the **guardrail that makes GEP safe to optimise**. GEP alone is maximised by recommending
the most obscure items in the catalogue — including obscure items that are obscure *because they
are bad*. Multiplying by quality means the objective rewards *under-exposed good* items
specifically. The combination $\mathrm{GEP} \times \mathrm{Qual}$ is a compact operationalisation of
"a deserving item that the popularity feedback loop has failed".

Note this uses the **explicit star rating**, the only place in the whole objective stack where the
original 1–5 signal survives — everywhere else it has been binarised for implicit-feedback NCF
training or thresholded at ≥4 for ground truth.

### 10.4 Term 3 — HDB, Harmonic Dual Balance

[fairness.py:78-86](fairness.py#L78-L86)

First, both other objectives are **normalised within the list** by their maxima
([fairness.py:51-66](fairness.py#L51-L66)):

$$n_i = \frac{\mathrm{DOPM}(u,i)}{\max_{k \in C}\mathrm{DOPM}(u,k)}, \qquad
s_i = \frac{S(u,i)}{\max_{k \in C} S(u,k)}, \qquad n_i, s_i \in [0,1]$$

(if the max is 0, values pass through unchanged.) Then:

$$\boxed{\;\mathrm{HDB}(i) = \frac{2\,n_i\,s_i}{n_i + s_i + \epsilon}, \qquad \epsilon = 10^{-8}\;}$$

This is the **harmonic mean** of the normalised DOPM and serendipity scores — structurally identical
to the F1 score, with $\epsilon$ guarding the $n_i = s_i = 0$ division.

**Why harmonic and not arithmetic?** The harmonic mean is dominated by the smaller argument:

| $n_i$ | $s_i$ | arithmetic | harmonic |
|---|---|---|---|
| 1.0 | 0.0 | **0.50** | **0.00** |
| 0.9 | 0.1 | 0.50 | 0.18 |
| 0.7 | 0.3 | 0.50 | 0.42 |
| 0.5 | 0.5 | 0.50 | 0.50 |

All four rows are arithmetically indistinguishable; harmonically they span the full range. A list of
30 items where 15 are pure-DOPM specialists and 15 are pure-serendipity specialists would look
perfectly balanced under an arithmetic mean. Under HDB it scores near zero, because **no individual
item** is balanced.

**This is the conceptual heart of the fairness objective.** It enforces balance *per item*, not
*per list*. Without it, the GA has an easy degenerate strategy: satisfy $f_1$ and $f_2$ with two
disjoint halves of the list. HDB closes that loophole and forces every recommended item to earn its
slot on both consumer axes before its provider-side terms are even considered.

### 10.5 The GA objective

[genetic_algorithm.py:166-168](genetic_algorithm.py#L166-L168)

$$f_3(C) = -F(C)$$

Note the structural difference from $f_1$ and $f_2$: those are means of *independent per-item*
scores, so a chromosome's objective value does not depend on which other items are in the list.
$f_3$ is **genuinely list-level** — the normalisation in §10.4 is relative to the maximum *within
the chromosome*, so adding one high-DOPM item rescales $n_i$ for every other item. Fairness is the
only objective that sees the list as a whole.

> **Caveat — list-relative normalisation is not comparable across lists.** Because $n_i$ and $s_i$
> are divided by the within-list maxima, $F(C)$ measures *internal balance*, not absolute
> attainment. A list of 30 mediocre-but-evenly-matched items can score higher on $F$ than a list of
> 30 excellent items with one outlier. Within a single NSGA-II run this is benign — the same
> transformation applies to every chromosome and the objective still orders lists consistently by
> the property it intends to measure — but $F(C)$ values should not be compared across users, and
> the reported "fairness" column of a results table is measuring balance rather than exposure
> equity in the Gini sense. The stakeholder-level exposure metrics reported separately by the
> evaluator (Provider Gini, exposure error) are the right instruments for the latter claim.

---

## 11. Stage 9 — Why these three objectives conflict

Multi-objective optimisation is only justified if the objectives genuinely trade off. They do:

**DOPM ⟷ Serendipity.** DOPM's multiplier rewards *rare genres the user under-consumes*, but its
$\hat r_{u,i}$ factor pulls toward the accuracy head. Serendipity's $\mathrm{Nov}$ factor rewards
*unrated items*, and unrated items tend to have weaker, more regressed NCF scores (fewer training
signals ⟹ embeddings closer to their $\mathcal N(0,0.01)$ init ⟹ scores closer to the population
mean). So maximising $f_2$ systematically depresses $f_1$'s accuracy factor.

**Serendipity ⟷ Fairness.** Both want low popularity (shared $\mathrm{Nov}\equiv\mathrm{GEP}$
factor), so they align on that axis — but fairness additionally demands high $\mathrm{Qual}$ *and*
high $\mathrm{HDB}$. HDB requires a **high normalised DOPM**, which pulls back toward accuracy.
Serendipity's relevance term does not care about the mean star rating at all. The two therefore
diverge on quality and on the DOPM half of HDB.

**DOPM ⟷ Fairness.** DOPM is maximised by high-$\hat r$, rare-genre items. Those items are
frequently *popular* within their niche (the canonical Film-Noir title is well known), so
$\mathrm{GEP}$ punishes exactly the items DOPM likes most.

Empirically this shows up as a genuinely multi-dimensional Pareto front — [pareto3d.py](pareto3d.py)
renders it from the fronts cached for the first `OMNIBAR_PARETO_SAMPLE = 100` users
([main.py:327-328](main.py#L327-L328)). If the objectives did not conflict, that front would
collapse to a point and the entire NSGA-II machinery would be unnecessary.

---

## 12. Stage 10 — NSGA-II evolutionary search

[genetic_algorithm.py](genetic_algorithm.py). Invoked at [main.py:311-323](main.py#L311-L323).

### 12.1 Problem formalisation

$$
\begin{aligned}
\text{minimise}\quad & \mathbf f(C) = \big(f_1(C),\; f_2(C),\; f_3(C)\big) \\
\text{where}\quad & f_1(C) = -\tfrac{1}{N}\textstyle\sum_{i\in C}\mathrm{DOPM}(u,i)\\
& f_2(C) = -\tfrac{1}{N}\textstyle\sum_{i\in C} S(u,i)\\
& f_3(C) = -F(C)\\
\text{subject to}\quad & C \subseteq P_u,\quad \lvert C\rvert = N = 30,\quad \lvert P_u\rvert = 200
\end{aligned}
$$

Everything is negated because pymoo minimises unconditionally
([genetic_algorithm.py:170-171](genetic_algorithm.py#L170-L171)).

**Search space size:** $\binom{200}{30} \approx 4.5 \times 10^{35}$. Exhaustive enumeration is
impossible by roughly 20 orders of magnitude; even a $10^9$-evaluations-per-second oracle would need
longer than the age of the universe. Hence a metaheuristic.

### 12.2 Chromosome representation

An integer vector $\mathbf x \in \{0,\dots,199\}^{30}$, where each gene is a **position in the
candidate pool**, not an item ID
([genetic_algorithm.py:133-140](genetic_algorithm.py#L133-L140)). Decoding is
`actual_movies = [candidate_pool[g] for g in x]`
([genetic_algorithm.py:152](genetic_algorithm.py#L152)).

Pool-index encoding rather than item-ID encoding is what makes the bounds `xl=0, xu=199` dense and
contiguous, which every pymoo operator assumes.

The representation is **permutation-like**: genes must be distinct (a list cannot recommend the same
film twice). Maintaining that invariant is the job of the three custom operators below — it is not
enforced by the type system.

### 12.3 Initial population

[genetic_algorithm.py:196-220](genetic_algorithm.py#L196-L220)

1. Map each PSNR-accepted variant from item IDs back to pool indices via `movie_to_pool_idx`.
2. If a variant maps to fewer than $N$ valid indices, pad with random unused pool indices; if more,
   truncate to $N$.
3. Top up with uniformly random $N$-subsets until at least `pop_size` chromosomes exist.
4. Wrap in `Population.new("X", initial_chromosomes)` and hand to NSGA-II as `sampling=pop`.

> **Note on population sizing.** The PSNR filter typically accepts ~800 variants, but
> `pop_size = 50`. Passing a pre-built `Population` as `sampling` means generation 0 is evaluated at
> its full size and then reduced to 50 by the first survival step. This is effectively a **large
> one-shot pre-selection**: the best 50 of ~800 high-quality seeds, chosen by non-dominated sorting
> on the real objectives. That is a strictly better initialisation than 50 random draws from the
> accepted set, but it also means generation 0 costs ~16× a normal generation. If wall-clock matters,
> subsampling `initial_variants` to a few hundred before constructing the Population is the obvious
> lever.

### 12.4 Operator 1 — Order Crossover (OX)

[genetic_algorithm.py:10-48](genetic_algorithm.py#L10-L48), $p_c = 0.9$.

Standard single-segment OX for permutations:

```
parent_a  = [ 5, 12,  3, 41,  7, 22, 18, ... ]
parent_b  = [41,  7,  5, 33, 12,  9,  3, ... ]
                    ↑ start      ↑ end          (2 random cut points)

child     = [ ., .,  3, 41,  7, ., ., ... ]     copy a[start..end]
            then fill remaining positions left-to-right with genes of b
            that are not already in the copied segment, in b's order
```

Implementation ([genetic_algorithm.py:23-35](genetic_algorithm.py#L23-L35)): initialise the child to
$-1$, copy $a[\text{start}{:}\text{end}{+}1]$, collect the unfilled positions, collect
`[g for g in parent_b if g not in copied]`, and zip them together. Produces 2 offspring per mating
by swapping parent roles.

**Why OX and not uniform/one-point crossover?** One-point crossover on a permutation produces
duplicates immediately (the same pool index can appear on both sides of the cut), yielding an
invalid list. OX is *closed* over the space of duplicate-free sequences by construction — it never
needs a repair pass to restore validity.

**Crucial limitation:** OX is a **recombination-only** operator. Every gene in a child comes from one
of its two parents. **The union of items present in the population can never grow through crossover
alone.** If generation 0 collectively covers only 60 of the 200 pool items, crossover will explore
subsets of those 60 forever.

### 12.5 Operator 2 — Replacement Mutation

[genetic_algorithm.py:51-81](genetic_algorithm.py#L51-L81), per-gene $p_m = 1/N = 1/30 \approx 0.033$.

For each individual:

1. Select positions where $\mathrm{Uniform}(0,1) < p_m$.
2. Compute `outside = np.setdiff1d(np.arange(200), individual)` — the pool indices **not currently
   in this chromosome** (170 of them).
3. Draw that many replacements from `outside` **without replacement** and write them in.

$$\mathbb E[\text{mutations per individual}] = N \cdot \tfrac1N = 1$$

**This is the only operator that introduces new items**, and it is what rescues the diversity
limitation of §12.4. The `setdiff1d` against the current chromosome is what preserves the
no-duplicates invariant — a naive random-integer mutation would break it.

The class sets `super().__init__(prob=1.0)` and keeps its own `prob_gene`
([genetic_algorithm.py:58-60](genetic_algorithm.py#L58-L60)), so pymoo always invokes `_do` and the
per-gene decision is made internally rather than by the framework.

The $1/N$ rate is the standard GA default: it makes exactly one gene change per individual in
expectation, which is the classic balance point between drift (too low ⟹ premature convergence) and
random walk (too high ⟹ crossover's accumulated structure is destroyed faster than selection can
exploit it).

### 12.6 Operator 3 — Sort-by-Score Repair

[genetic_algorithm.py:84-98](genetic_algorithm.py#L84-L98)

```python
Y[i] = genes[np.lexsort((genes, -scores))]
```

Every chromosome is canonicalised by sorting its genes by NCF score descending, ties broken by
ascending gene index (`pool_scores` is precomputed at
[genetic_algorithm.py:126-128](genetic_algorithm.py#L126-L128)).

This small operator does **three separate jobs**, and it is worth being explicit about all of them:

**(a) It makes duplicate elimination work on the right equivalence class.** The three objectives are
all order-invariant — $f_1$ and $f_2$ are means, $f_3$ is a mean of per-item terms. Two chromosomes
containing the same 30 items in different orders are therefore *identical* in objective space but
*different* as arrays. With `eliminate_duplicates=True`
([genetic_algorithm.py:229](genetic_algorithm.py#L229)) but no canonicalisation, pymoo would happily
retain $30!$ representations of a single solution, and the population would silently collapse to a
handful of distinct item-sets padded out with permutations. Canonicalising means **duplicate
elimination operates on the item set**, which is the true decision variable.

**(b) It makes the output ranking correct for free.** Top-$k$ metrics — NDCG@k, MAP@k, precision@k —
are position-sensitive. Because repair leaves every chromosome sorted best-first by NCF score, the
Pareto-optimal list is *already* in a sensible presentation order when it is returned. No separate
re-ranking pass is needed, and no accuracy is lost to arbitrary ordering.

**(c) It shrinks the effective search space by $30!$.** By collapsing every permutation orbit to a
single representative, the GA searches the space of $\binom{200}{30}$ *sets* rather than
$\binom{200}{30}\cdot 30!$ *sequences*. That is the difference between a hard problem and an
intractable one.

### 12.7 Algorithm configuration

[genetic_algorithm.py:222-239](genetic_algorithm.py#L222-L239)

```python
algorithm = NSGA2(
    pop_size=50,
    sampling=pop,                        # PSNR-filtered seeds
    crossover=OrderCrossover(prob=0.9),
    mutation=ReplacementMutation(prob=1/30),
    repair=SortByScoreRepair(),
    eliminate_duplicates=True,
)
res = minimize(problem, algorithm, termination=('n_gen', 200), seed=42, verbose=False)
```

**NSGA-II's own machinery**, which the code inherits from pymoo unchanged (Deb et al., 2002):

*Fast non-dominated sorting.* Solution $\mathbf a$ **dominates** $\mathbf b$ iff
$f_k(\mathbf a) \le f_k(\mathbf b)$ for all $k \in \{1,2,3\}$ and $f_k(\mathbf a) < f_k(\mathbf b)$
for at least one $k$. The population is partitioned into fronts $\mathcal F_1$ (non-dominated),
$\mathcal F_2$ (dominated only by $\mathcal F_1$), and so on, in $O(m n^2)$ time.

*Crowding distance.* Within a front, each solution's crowding distance is the sum over objectives of
the normalised gap between its two neighbours along that objective; boundary solutions get
$\infty$. This is a **diversity-preservation** measure in objective space — it stops the population
from clustering in one region of the Pareto front.

*Selection.* Binary tournament on the **crowded-comparison operator** $\prec_n$: prefer lower front
rank; if equal, prefer larger crowding distance (i.e. the more isolated solution).

*Elitist survival.* Parents and offspring are merged into a size-$2\mu$ pool and the best $\mu$ are
kept, filling fronts in order and using crowding distance to break the tie on the last partially
admitted front. Elitism guarantees non-dominated solutions are never lost.

**Determinism.** Two independent seeds are set: `np.random.seed(SEED + user_idx)` before the call
([main.py:310](main.py#L310)), which governs the numpy RNG used in initial-population padding, and
`seed=42` inside `minimize` ([genetic_algorithm.py:237](genetic_algorithm.py#L237)), which governs
pymoo's internal `random_state`. Per-user seed offsetting matters — a fixed seed for all users would
make the padding of every user's initial population identically correlated.

**Total evaluations per user:** $\approx 800$ (generation 0) $+ \; 50 \times 200 = 10{,}800$
chromosome evaluations, each costing 30 DOPM lookups, 30 serendipity computations, and one fairness
pass.

---

## 13. Stage 11 — Compromise selection from the Pareto front

[genetic_algorithm.py:241-275](genetic_algorithm.py#L241-L275)

NSGA-II returns a **set** of non-dominated solutions, `res.X` with fitnesses `res.F` of shape
$(n_{\text{pareto}}, 3)$. But a recommender must show **one** list. Something must break the tie, and
by definition no dominance-based argument can — every solution on the front is incomparable to every
other.

### 13.1 The method — compromise programming

$$
\begin{aligned}
\text{ideal}_k &= \min_{p}\, F_{p,k} && \text{(best achieved value per objective)}\\
\text{nadir}_k &= \max_{p}\, F_{p,k} && \text{(worst achieved value per objective)}\\
\Delta_k &= \max(\text{nadir}_k - \text{ideal}_k,\; \text{guard}) && \text{(zero-range guard)}\\[4pt]
\tilde F_{p,k} &= \frac{F_{p,k} - \text{ideal}_k}{\Delta_k} \;\in [0,1] && \text{(min–max normalise)}\\[4pt]
d_p &= \lVert \tilde{\mathbf F}_p \rVert_2 = \sqrt{\textstyle\sum_{k=1}^{3}\tilde F_{p,k}^2}\\[4pt]
p^\star &= \arg\min_p\, d_p
\end{aligned}
$$

This is **compromise programming with $p=2$** (Zeleny) — equivalently, the solution nearest the
utopia point under the Euclidean metric on min-max-normalised objectives. It is also the numerator
half of TOPSIS (TOPSIS additionally maximises distance from the nadir point; this implementation does
not).

$\Delta_k$ is guarded against division by zero at
[genetic_algorithm.py:256-257](genetic_algorithm.py#L256-L257) — necessary when the front is a single
point, or when one objective happens to be constant across the front.

### 13.2 Why min-max normalisation is essential here

The three objectives live on wildly different scales: DOPM is unbounded above (§8.6), serendipity is
in $[0,1]$ but concentrates in roughly $[0, 0.3]$ in practice, and fairness is in $[0,1]$ but sits
lower still because it is a triple product. An unnormalised $L_2$ distance would be **completely
dominated by DOPM**, and the "compromise" solution would in fact be the DOPM-argmax — silently
turning a 3-objective method into a 1-objective one.

Min-max normalisation against the front's own ideal and nadir puts all three on $[0,1]$ **relative to
what was actually achievable for this user**, which is the right reference frame: the question being
asked is "which solution gives up the least, relative to the best trade available", not "which
solution has the largest raw numbers".

### 13.3 What "closest to ideal" means geometrically

The ideal point $(\text{ideal}_1, \text{ideal}_2, \text{ideal}_3)$ is, by construction, **not
attainable** — if it were, it would dominate the entire front and the front would be that single
point. It represents "best DOPM *and* best serendipity *and* best fairness, simultaneously". The
selected solution is the one minimising Euclidean regret against that fiction.

The $L_2$ norm's specific behaviour matters. Compared to $L_1$ (which would be indifferent between
"sacrifice 0.6 on one objective" and "sacrifice 0.3 on two"), $L_2$ **penalises concentrated
sacrifice**: $0.6^2 = 0.36$ versus $2 \times 0.3^2 = 0.18$. It therefore prefers solutions that are
moderately good on all three axes over solutions that are excellent on two and poor on one — the same
philosophy as HDB in §10.4, applied one level up, at the level of the whole solution rather than the
individual item. This consistency between the item-level and solution-level tie-breakers is a
coherent design choice worth stating explicitly.

### 13.4 Fallbacks and logging

- Pool smaller than $N$ ⟹ return the whole pool, no Pareto front
  ([genetic_algorithm.py:180-183](genetic_algorithm.py#L180-L183)).
- Empty result set ⟹ fall back to the first seed variant
  ([genetic_algorithm.py:245-247](genetic_algorithm.py#L245-L247)).
- The full front is converted back to positive-sense metrics and returned for analysis
  ([genetic_algorithm.py:268-274](genetic_algorithm.py#L268-L274)):

  ```python
  pareto_metrics = [{"dopm": -f[0], "serendipity": -f[1], "fairness": -f[2]} for f in pareto_fitness]
  ```

  These are cached for the first 100 users ([main.py:327-328](main.py#L327-L328)) and written to
  `results/{dataset}/predictions/omnibar_pareto_fronts.json`, which is what
  [pareto3d.py](pareto3d.py) renders as the 3D front figure.

---

## 14. Stage 12 — Post-processing and final recommendation

### 14.1 Length normalisation

[main.py:229-248](main.py#L229-L248), `ensure_recommendation_length()`.

```
1. Walk the list; keep the first occurrence of each item, drop repeats.
2. Stop early if n items have been collected.
3. If still short, walk the candidate pool (score-descending) and append
   any item not already present, until n items or the pool is exhausted.
```

Applied twice: to each PSNR-accepted variant before seeding
([main.py:303](main.py#L303)), and to the final selected list
([main.py:324-326](main.py#L324-L326)) with $n = N_{\text{MAX\_REC}} = 30$.

The backfill draws from a pool that is already sorted by NCF score descending, so any padding is by
the highest-scoring not-yet-included items — the least damaging possible filler for accuracy metrics.

### 14.2 Index-space to ID-space conversion

[main.py:415-428](main.py#L415-L428). OMNI-BAR works internally in contiguous **index space**
(`user_idx` $\in [0, \lvert U\rvert)$, `item_idx` $\in [0, \lvert M\rvert)$) because that is what
embedding tables and NumPy matrices require. The evaluation framework and all baselines work in
original **MovieLens ID space**. Two dictionaries are emitted:

```python
omnibar_recs_id      = {user_id: [item_id, ...]}                    # the ranked list
omnibar_pred_r_id    = {user_id: {item_id: float(R_hat[u, i])}}     # scores, for score-aware metrics
```

### 14.3 Caching

[main.py:334-360](main.py#L334-L360), `get_or_run_msrs()`. Predictions land in
`results/{dataset}/predictions/omnibar_recommendations.json` and are reloaded on subsequent runs. To
force a re-run, delete that file. Note the Pareto fronts are cached separately and their absence is
handled gracefully (the 3D plot is skipped with a warning).

### 14.4 Evaluation

[main.py:434-448](main.py#L434-L448) hands OMNI-BAR's lists, alongside all baselines, to
`run_full_comparison()` in [compare_models.py](compare_models.py), which evaluates every model on the
same three stakeholder groups described in the module docstring
([main.py:14-24](main.py#L14-L24)):

| Stakeholder | Metrics |
|---|---|
| **Consumer** (users) | Precision, Recall, NDCG, MAP, F1, Diversity (ILD), Explainability, Novelty, Serendipity |
| **Producer** (items) | Provider Reach, Catalog Coverage, Long-tail Coverage, Mean Provider Exposure, Provider Gini, Provider Exposure Error |
| **System** (platform) | Fairness, Exposure Gini, JS Divergence, Genre Coverage, System Utility |

---

## 15. Complete hyperparameter reference

### 15.1 OMNI-BAR pipeline

| Constant | Value | Env override | Source | Role |
|---|---|---|---|---|
| `SEED` | 42 | — | [main.py:65](main.py#L65) | global reproducibility |
| `N_MAX_REC` | 30 | — | [main.py:66](main.py#L66) | final list length $N$ |
| `N_CANDIDATE_POOL` | 200 | `OMNIBAR_CANDIDATE_POOL` | [main.py:67](main.py#L67) | candidate pool size $K$; the accuracy floor |
| `OMNIBAR_VARIATIONS` | 1000 | `OMNIBAR_VARIATIONS` | [main.py:69](main.py#L69) | roulette variants per user |
| `OMNIBAR_ROULETTE_POOL_SIZE` | 50 | `OMNIBAR_ROULETTE_POOL_SIZE` | [main.py:70](main.py#L70) | roulette restricted to top-50 |
| `OMNIBAR_POP_SIZE` | 50 | `OMNIBAR_POP_SIZE` | [main.py:71](main.py#L71) | NSGA-II $\mu$ |
| `OMNIBAR_GENERATIONS` | 200 | `OMNIBAR_GENERATIONS` | [main.py:72](main.py#L72) | NSGA-II generations |
| `OMNIBAR_PARETO_SAMPLE` | 100 | `OMNIBAR_PARETO_SAMPLE` | [main.py:76](main.py#L76) | users whose front is cached for plotting |
| PSNR percentiles | 10 / 90 | — | [main.py:297-298](main.py#L297-L298) | sweet-spot bounds |
| PSNR `max_val` | 1.0 | — | [main.py:299](main.py#L299) | sigmoid peak |

### 15.2 NCF

| Constant | Value | Source |
|---|---|---|
| `EMB_DIM` | 32 | [ncf_model.py:4](ncf_model.py#L4) |
| `MLP_LAYERS` | [64, 32, 16] | [ncf_model.py:5](ncf_model.py#L5) |
| `DROPOUT` | 0.2 | [ncf_model.py:6](ncf_model.py#L6) |
| `EPOCHS` | 20 | [ncf_trainer.py:9](ncf_trainer.py#L9) |
| `LR` | 0.001 | [ncf_trainer.py:10](ncf_trainer.py#L10) |
| `BATCH_SIZE` | 256 | [data_loader.py:11](data_loader.py#L11) |
| `NEG_SAMPLES` | 4 | [data_loader.py:12](data_loader.py#L12) |
| NCF val fraction | 0.1 of train positives | [data_loader.py:230](data_loader.py#L230) |

### 15.3 Objective functions

| Symbol | Value | Meaning | Source |
|---|---|---|---|
| $\varepsilon$ | 0.01 | DOPM genre-novelty floor | [dopm.py:14](dopm.py#L14) |
| $\rho$ | 0.5 | relevance blend (semantic ↔ behavioural) | [serendipity.py:19](serendipity.py#L19) |
| $\alpha$ | 0.5 | Jaccard weight in unexpectedness | [serendipity.py:19](serendipity.py#L19) |
| $\beta$ | 0.5 | semantic weight in unexpectedness | [serendipity.py:19](serendipity.py#L19) |
| $\delta$ | 0.05 | history decay rate | [serendipity.py:19](serendipity.py#L19) |
| reviews/item | ≤ 3 | BERT input cap | [serendipity.py:103](serendipity.py#L103) |
| encoder | `all-MiniLM-L6-v2`, 384-d | sentence embedding model | [serendipity.py:19](serendipity.py#L19) |
| $\epsilon$ | $10^{-8}$ | HDB division guard | [fairness.py:9](fairness.py#L9) |
| max rating | 5.0 | quality denominator | [fairness.py:32](fairness.py#L32) |

### 15.4 GA operators

| Parameter | Value | Source |
|---|---|---|
| Crossover | Order Crossover (OX), $p_c = 0.9$ | [genetic_algorithm.py:226](genetic_algorithm.py#L226) |
| Mutation | Replacement, $p_m = 1/N \approx 0.033$ per gene | [genetic_algorithm.py:227](genetic_algorithm.py#L227) |
| Repair | Sort by NCF score desc, gene idx asc | [genetic_algorithm.py:228](genetic_algorithm.py#L228) |
| Duplicate elimination | on | [genetic_algorithm.py:229](genetic_algorithm.py#L229) |
| pymoo seed | 42 | [genetic_algorithm.py:237](genetic_algorithm.py#L237) |

---

## 16. Computational complexity

### 16.1 One-time, per dataset

| Phase | Complexity | Notes |
|---|---|---|
| NCF training | $O(E \cdot \lvert \mathcal D\rvert \cdot d)$ | $E=20$, $\lvert\mathcal D\rvert = 5\times$ train positives, $d$ = network width |
| $\hat{\mathbf R}$ materialisation | $O(\lvert U\rvert \lvert M\rvert d)$ | batched, one pass |
| BERT encoding | $O(\lvert M\rvert \cdot 3 \cdot L_{\text{transformer}})$ | **cached to `.npy`, runs once ever** |
| Semantic distance matrix | $O(\lvert M\rvert^2 \cdot 384)$ | one BLAS GEMM; 11 MB (100K) / 55 MB (1M) |
| DOPM fit | $O(\lvert U\rvert \lvert M\rvert \lvert G\rvert)$ | two GEMMs; the dominant term is $\mathbf S\mathbf{MG}^\top$ |
| Fairness fit | $O(\lvert M\rvert)$ | trivial |
| Audience sets | $O(\lvert \mathcal R\rvert)$ | one pass over ratings |

### 16.2 Per user, per OMNI-BAR run

| Phase | Complexity | Approximate cost |
|---|---|---|
| Candidate selection | $O(\lvert M\rvert)$ | argpartition + sort of 200 |
| Roulette generation | $O(V \cdot N)$ | $1000 \times 30 = 3\times10^4$ |
| PSNR filtering | $O(V \cdot N)$ | $3\times10^4$ + one percentile pass |
| **NSGA-II** | $O\big(g \cdot \mu \cdot N \cdot (\lvert H_u\rvert + 1)\big)$ | **dominant** |
| Non-dominated sorting | $O(g \cdot m \mu^2)$, $m=3$ | $200 \times 3 \times 2500 = 1.5\times10^6$ |
| Compromise selection | $O(n_{\text{pareto}} \cdot 3)$ | negligible |

**Where the time actually goes.** Objective evaluation is
$\approx 10{,}800$ chromosomes × 30 items = $3.2\times10^5$ per-item objective computations per
user. Of the three objectives:

- **DOPM** is $O(1)$ per item — a single lookup into the precomputed $\boldsymbol\Lambda$ matrix.
- **Fairness** is $O(N)$ per chromosome — cheap, all terms precomputed.
- **Serendipity** is $O(\lvert H_u\rvert)$ per item, because both
  `calculate_unexpectedness` and `calculate_reinforcement_relevance` loop over the entire history.

For a user with $\lvert H_u\rvert = 100$, that is $3.2\times10^5 \times 100 = 3.2\times10^7$ inner
iterations **for a single user**. Serendipity is therefore roughly two orders of magnitude more
expensive than the other two objectives combined, and it sets the runtime of the whole study.

**The obvious optimisation, not currently implemented:** both serendipity loops depend only on
$(i, H_u)$ and not on the chromosome. Since $i$ ranges over the 200-item candidate pool and $H_u$ is
fixed for the duration of a user's optimisation, the entire serendipity vector could be precomputed
once per user — 200 computations instead of $3.2\times10^5$, a ~1600× reduction on the dominant
cost. The same argument applies to the DOPM per-item scores (already $O(1)$, but the dict
construction repeats). This is the single highest-value performance change available.

### 16.3 Practical levers

| Goal | Change |
|---|---|
| Fast smoke test | `EVAL_USER_LIMIT=20 OMNIBAR_GENERATIONS=20 OMNIBAR_VARIATIONS=100` |
| Better convergence | raise `OMNIBAR_POP_SIZE` and `OMNIBAR_GENERATIONS` together (μ and g interact) |
| Tighter accuracy floor | lower `OMNIBAR_CANDIDATE_POOL` |
| Wider seed diversity | widen PSNR percentiles toward 0/100 |
| Cut generation-0 cost | subsample `initial_variants` before `Population.new` |

---

## 17. Worked end-to-end trace for a single user

Take ML-100K, `user_idx = 0`, with a train history of 150 items.

**1. Split.** 150 train interactions define $H_0$. The user has 12 held-out items rated ≥ 4, so
$\mathrm{GT}_0$ has 12 elements and user 0 is in $U_{\text{eval}}$.

**2. NCF.** Row $\hat{\mathbf R}_0 \in (0,1)^{1682}$ is read from the precomputed matrix.

**3. Candidate pool.** Mask the 150 seen items, leaving 1,532 unseen. Take the top 200 by score,
sorted descending:
$P_0 = [\,i_{(1)}, i_{(2)}, \dots, i_{(200)}\,]$ with, say, scores from 0.982 down to 0.734.
`rec_size = min(30, 200) = 30`.

**4. Roulette.** Restrict to the top 50 ($\hat r \ge 0.891$, say), normalise to probabilities, and
draw 1000 lists of 30 items each without replacement. Each is re-sorted by score descending.

**5. PSNR.** The reference is $P_0[0{:}30]$, with score vector $\mathbf o$. For each of the 1000
variants compute $\mathrm{PSNR}(\mathbf o, \mathbf s^{(t)})$. Suppose the distribution runs
28 – 47 dB with $\tau^{\text{low}} = 31.2$, $\tau^{\text{high}} = 43.8$. About 800 variants land
inside and become $P_0^{\text{seed}}$; each is deduplicated and padded to exactly 30.

**6. NSGA-II.** Seeds are mapped to pool indices and evaluated:

- $f_1$: for each of the 30 items, look up $\boldsymbol\Lambda_{0,i}$, multiply by $\hat r_{0,i}$,
  average, negate.
- $f_2$: for each item, compute relevance (semantic cosine against $\mathbf p_0$, blended with mean
  Jaccard audience similarity over the 150 history items), unexpectedness (weighted mean of
  $0.5 d^{\text{jac}} + 0.5 d^{\text{sem}}$ over the 150 history items), and popularity novelty;
  multiply with the $\log_2(1+\cdot)$ compression; average; negate.
- $f_3$: normalise the 30 DOPM and 30 serendipity values by their within-list maxima, compute
  HDB per item, multiply by GEP and quality, average, negate.

Generation 0 is reduced to 50 survivors by non-dominated sorting + crowding. Then 200 generations of
tournament selection → OX(0.9) → replacement mutation(1/30) → score-sort repair → duplicate
elimination → elitist survival.

**7. Compromise.** Suppose the final front holds 23 non-dominated lists. Min-max normalise the
$23 \times 3$ fitness matrix against its own ideal and nadir, compute the $L_2$ norm of each row,
take the argmin. That chromosome decodes to 30 item indices, already ranked by NCF score.

**8. Output.** Deduplicate, backfill from $P_0$ if short, map `item_idx → item_id`, emit alongside a
`{item_id: score}` dictionary. Written to
`results/ml-100k/predictions/omnibar_recommendations.json`; the 23-row front is written to
`omnibar_pareto_fronts.json` for the 3D plot.

---

## 18. Known limitations and threats to validity

Collected from the caveats above, in rough order of how much a reviewer would care.

1. **Serendipity's "recency" weighting is not recency-based** (§9.3). The history is iterated from a
   Python `set`, so the exponential decay weights are applied in hash order. Either fix it by
   carrying timestamps, or remove the recency framing from the write-up.

2. **The IMDb review linkage covers ML-100K only** (§2.4). ML-1M silently falls back to a synthetic
   `"{title} is a {genres} movie."` sentence, which materially weakens the semantic distance signal.
   Cross-dataset serendipity comparisons are not apples-to-apples.

3. **Popularity statistics are computed on the full ratings file, not the train split** (§9.4). This
   leaks hold-out information into both $\mathrm{Nov}(i)$ and $\mathrm{GEP}(i)$. The effect is small
   but the fix is a two-line change inside `build_canonical_split`.

4. **Serendipity novelty and fairness GEP are the same function** (§10.2). Objectives $f_2$ and $f_3$
   share a common factor, so the three objectives are not independent. Present this as a design
   coupling, not as three orthogonal criteria.

5. **Fairness normalisation is list-relative** (§10.5), so $F(C)$ measures internal balance rather
   than absolute exposure equity, and is not comparable across users. Use the evaluator's Provider
   Gini / exposure-error metrics for exposure-equity claims.

6. **DOPM is unbounded** (§8.6) and its scale depends on $\lvert M\rvert$ and the genre distribution.
   Normalise before reporting it in a cross-dataset table.

7. **Held-out positives can be drawn as NCF negatives** (§3.3). Pessimistic rather than optimistic,
   and shared by every model on the split, but worth disclosing.

8. **Random rating-level split, not temporal** (§3.1). The protocol measures matrix completion, not
   future prediction.

9. **Roulette inclusion probabilities are not exactly proportional to score** (§6.3) because NumPy's
   without-replacement sampling renormalises successively. Ordering is preserved; exact marginals are
   not.

10. **A single compromise solution is reported** (§13). The chosen point depends on the $L_2$ metric
    and on min-max normalisation against a front whose extent varies per user. A sensitivity analysis
    over $p \in \{1, 2, \infty\}$ would strengthen the result considerably and is cheap to run, since
    the full fronts are already cached for 100 users.

---

## Appendix — Every formula in one place

**NCF**
$$\hat r_{u,i} = \sigma\!\big(\mathbf w^\top[\,\mathbf e^{G}_u \odot \mathbf e^{G}_i \;\Vert\; \mathrm{MLP}([\mathbf e^{M}_u \Vert \mathbf e^{M}_i])\,] + b\big)$$

**Candidate pool**
$$P_u = \operatorname*{arg\,top-}_{i \in M\setminus H_u}{}^{200}\ \hat r_{u,i}$$

**Roulette**
$$p_i = \hat r_{u,i} \Big/ \textstyle\sum_{j\in\tilde P_u}\hat r_{u,j}$$

**PSNR**
$$\mathrm{MSE} = \tfrac1N\textstyle\sum_k (o_k - s_k)^2, \qquad \mathrm{PSNR} = 10\log_{10}\!\big(1/\mathrm{MSE}\big)$$
$$\text{accept} \iff \mathrm{Percentile}_{10}(\Psi_u) \le \mathrm{PSNR} \le \mathrm{Percentile}_{90}(\Psi_u)$$

**DOPM**
$$\mathrm{IGF}_g = 1 + \ln(\lvert M\rvert / T_g)$$
$$\mathrm{fatigue}_{u,g} = \mathbf N_{u,g}/n_u, \qquad \mathrm{nov}_{u,g} = \max(0.01,\, 1 - \mathrm{fatigue}_{u,g})$$
$$\lambda_{u,i} = \tfrac{1}{\lvert G_i\rvert}\textstyle\sum_{g\in G_i}\mathrm{nov}_{u,g}\,\mathrm{IGF}_g, \qquad \mathrm{DOPM}(u,i) = \hat r_{u,i}\,\lambda_{u,i}$$

**Serendipity**
$$d^{\text{sem}}_{i,j} = \mathrm{clip}(1 - \cos(\mathbf v_i, \mathbf v_j), 0, 1), \qquad d^{\text{jac}}_{i,j} = 1 - J(G_i, G_j)$$
$$\mathrm{Rel}(u,i) = 0.5\cdot\tfrac{\cos(\mathbf p_u,\mathbf v_i)+1}{2} + 0.5\cdot\tfrac{1}{\lvert H_u\rvert}\textstyle\sum_{j\in H_u} J(A_i, A_j)$$
$$\mathrm{Unexp}(u,i) = \frac{\sum_k e^{-0.05k}\,[\,0.5\,d^{\text{jac}}_{i,j_k} + 0.5\,d^{\text{sem}}_{i,j_k}\,]}{\sum_k e^{-0.05k}}$$
$$\mathrm{Nov}(i) = 1 - \mathrm{pop}_i/\mathrm{pop}_{\max}$$
$$S(u,i) = \mathrm{Rel}(u,i)\cdot\log_2\!\big(1+\mathrm{Unexp}(u,i)\big)\cdot\mathrm{Nov}(i)$$

**Fairness**
$$n_i = \tfrac{\mathrm{DOPM}(u,i)}{\max_{k\in C}\mathrm{DOPM}(u,k)}, \qquad s_i = \tfrac{S(u,i)}{\max_{k\in C}S(u,k)}$$
$$\mathrm{HDB}(i) = \frac{2 n_i s_i}{n_i + s_i + 10^{-8}}, \quad \mathrm{GEP}(i) = 1 - \tfrac{\mathrm{pop}_i}{\mathrm{pop}_{\max}}, \quad \mathrm{Qual}(i) = \tfrac{\bar r_i}{5}$$
$$F(C) = \tfrac{1}{\lvert C\rvert}\textstyle\sum_{i\in C}\mathrm{HDB}(i)\,\mathrm{GEP}(i)\,\mathrm{Qual}(i)$$

**NSGA-II objectives**
$$\min\ \mathbf f(C) = \Big(-\tfrac1N\textstyle\sum_{i\in C}\mathrm{DOPM}(u,i),\; -\tfrac1N\textstyle\sum_{i\in C}S(u,i),\; -F(C)\Big)$$

**Compromise selection**
$$\tilde F_{p,k} = \frac{F_{p,k} - \min_q F_{q,k}}{\max_q F_{q,k} - \min_q F_{q,k}}, \qquad p^\star = \arg\min_p \sqrt{\textstyle\sum_{k=1}^{3}\tilde F_{p,k}^2}$$
