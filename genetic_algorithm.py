import os

def _env(name: str, default: str) -> str:
    """Read OMNIBAR_<name>, falling back to the legacy MSRS_<name>.

    The model was renamed from MSRS to OMNI-BAR. Run scripts and shell history
    predating the rename still export MSRS_*, so both spellings are honoured
    and OMNIBAR_* wins when both are set.
    """
    return os.environ.get(f"OMNIBAR_{name}", os.environ.get(f"MSRS_{name}", default))


import numpy as np
from pymoo.core.problem import Problem
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.core.repair import Repair
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.core.population import Population

#: Weight of the mean-NCF-relevance axis when picking ONE solution off the Pareto
#: front (see run_nsga2_optimization). 0.0 = previous behaviour: the compromise
#: point ignores relevance entirely. 1.0 = relevance weighted equally with each
#: objective. This changes only which Pareto point is returned, never the search.
SELECTION_ACC_WEIGHT = float(_env("SELECTION_ACC_WEIGHT", "0.0"))

class OrderCrossover(Crossover):
    """
    Order Crossover (OX) for permutation chromosomes.
    """
    def __init__(self, prob=0.9):
        super().__init__(n_parents=2, n_offsprings=2, prob=prob)

    @staticmethod
    def _make_child(parent_a, parent_b, random_state):
        n_var = len(parent_a)
        if n_var < 2:
            return parent_a.copy()

        child = np.full(n_var, -1, dtype=parent_a.dtype)

        start, end = sorted(random_state.choice(n_var, size=2, replace=False))
        child[start:end + 1] = parent_a[start:end + 1]

        child_values = set(child[start:end + 1])
        fill_positions = [idx for idx in range(n_var) if child[idx] == -1]
        fill_values = [gene for gene in parent_b if gene not in child_values]

        for idx, gene in zip(fill_positions, fill_values):
            child[idx] = gene

        return child

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        _, n_matings, n_var = X.shape
        Y = np.empty((self.n_offsprings, n_matings, n_var), dtype=X.dtype)

        for k in range(n_matings):
            parent_a = X[0, k].astype(int)
            parent_b = X[1, k].astype(int)

            Y[0, k] = self._make_child(parent_a, parent_b, random_state)
            Y[1, k] = self._make_child(parent_b, parent_a, random_state)

        return Y


class ReplacementMutation(Mutation):
    """
    Replacement mutation: with probability ``prob`` per gene, swap the item
    for a random candidate-pool item not already in the list. This is what
    lets new items enter the population (crossover only recombines items
    already present in the parents).
    """
    def __init__(self, prob):
        super().__init__(prob=1.0)
        self.prob_gene = prob

    def _do(self, problem, X, *args, random_state=None, **kwargs):
        Y = X.copy().astype(int)
        n_individuals, n_var = Y.shape
        pool_size = problem.xu[0] + 1 if np.ndim(problem.xu) else problem.xu + 1
        pool_size = int(pool_size)

        for i in range(n_individuals):
            mutate_positions = np.flatnonzero(random_state.random(n_var) < self.prob_gene)
            if len(mutate_positions) == 0:
                continue

            outside = np.setdiff1d(np.arange(pool_size), Y[i])
            if len(outside) == 0:
                continue

            n_mut = min(len(mutate_positions), len(outside))
            replacements = random_state.choice(outside, size=n_mut, replace=False)
            Y[i, mutate_positions[:n_mut]] = replacements

        return Y


class SortByScoreRepair(Repair):
    """
    Canonicalize every chromosome by sorting its genes by NCF score
    (highest first). Two lists with the same items become identical, so
    NSGA-II's duplicate elimination works on the item *set*, and the final
    list comes out already ranked best-first (helps NDCG@k / MAP@k).
    """
    def _do(self, problem, X, **kwargs):
        Y = X.copy().astype(int)
        for i in range(len(Y)):
            genes = Y[i]
            scores = problem.pool_scores[genes]
            # lexsort: primary key = score desc, tie-break = gene index asc
            Y[i] = genes[np.lexsort((genes, -scores))]
        return Y




class RecommendationListProblem(Problem):
    """
    Custom pymoo Problem for optimizing a recommendation list of size N.
    
    Decision Variables:
    - An integer vector X of size N, where each element is an index in the candidate movie pool [0, K-1].
    
    Conflicting Objectives to Minimize (using negative values for maximization):
    1. f1 = -DOPM (Mean full DOPM score)
    2. f2 = -Serendipity (Mean full serendipity score)
    3. f3 = -CAPE (Capacity-Aware Progressive Exposure equity)

    CAPE (see fairness.py) reuses nothing from DOPM or Serendipity: it is built
    from addressable demand, realised cross-user exposure, and genre calibration.
    Its state is frozen for the duration of one user's run (fairness_model.begin_user)
    and committed after the Pareto solution is chosen, so the fitness function is
    stationary within a run.
    """
    def __init__(self, user_idx, candidate_pool, ncf_scores, dopm_recommender, serendipity_model, fairness_model, user_history, N=10):
        self.user_idx = user_idx
        self.candidate_pool = candidate_pool  # List of actual item_idx
        self.ncf_scores = ncf_scores          # NCF scores for this user across all items
        self.dopm = dopm_recommender
        self.serendipity = serendipity_model
        self.fairness_model = fairness_model
        self.user_history = user_history
        self.N = N

        # NCF score of each candidate-pool position (used by SortByScoreRepair)
        self.pool_scores = np.asarray(
            [float(ncf_scores[m]) for m in candidate_pool], dtype=np.float64
        )

        # Precompute user preference vector for fast semantic relevance calculations
        self.user_pref_vector = self.serendipity.compute_user_preference_vector(user_history)
        
        super().__init__(
            n_var=N,
            n_obj=3,
            n_ieq_constr=0,
            xl=0,
            xu=len(candidate_pool) - 1,
            vtype=int
        )

    def _evaluate(self, X, out, *args, **kwargs):
        # X shape is (pop_size, N)
        pop_size = len(X)
        f1 = np.zeros(pop_size)
        f2 = np.zeros(pop_size)
        f3 = np.zeros(pop_size)

        for p in range(pop_size):
            # Map chromosome indices to actual movie indices in the candidate pool
            movie_pool_indices = X[p].astype(int)
            actual_movies = [self.candidate_pool[idx] for idx in movie_pool_indices]
            
            # 1. DOPM: average full DOPM score
            dopm_scores = [
                self.dopm.calculate_dopm(self.user_idx, m, self.ncf_scores[m])
                for m in actual_movies
            ]
            f1[p] = -np.mean(dopm_scores)
            
            # 2. Serendipity: average full serendipity score
            ser_scores = [self.serendipity.calculate_serendipity(self.user_history, self.user_pref_vector, m) for m in actual_movies]
            f2[p] = -np.mean(ser_scores)

            # 3. CAPE fairness (state frozen for this user; see fairness.py)
            f3[p] = -self.fairness_model.compute_fairness(actual_movies, self.user_idx)

        # Pymoo minimizes all objectives
        out["F"] = np.column_stack([f1, f2, f3])

def _ks_pick(pareto_metrics, pareto_solutions, candidate_pool, ks_config, fallback_list):
    """Kalai-Smorodinsky pick from the SAME front the existing heuristic chose from.

    Purely a second reading of the finished front: the search, the objectives and
    the existing heuristic's choice are untouched. Falls back to the existing
    heuristic's list when KS cannot select (front too small, or the configured
    hard minimums leave nothing), and says so in the returned info.
    """
    from ks_selection import InfeasibleFrontError, select_from_records

    info = {"list": fallback_list, "fallback": None, "strict_robust_agree": None, "position": None}
    try:
        result = select_from_records(pareto_metrics, ks_config)
    except InfeasibleFrontError:
        info["fallback"] = "infeasible"
        return info
    if result.status != "ok":
        info["fallback"] = result.status
        return info
    pos = int(result.selected["strict"]["position"])
    info.update({
        "list": [candidate_pool[idx] for idx in pareto_solutions[pos].astype(int)],
        "position": pos,
        "strict_robust_agree": bool(result.strict_robust_agree),
    })
    return info


def run_nsga2_optimization(user_idx, candidate_pool, ncf_scores, dopm_recommender,
                           serendipity_model, fairness_model, user_history,
                           initial_population_variants,
                           N=10, pop_size=50, n_generations=500, ks_config=None):
    """
    Runs NSGA-II multi-objective optimization to find the Pareto optimal 
    recommendation lists for a single user.

    ks_config : optional ks_selection.SelectionConfig. When given, a THIRD value is
        returned: a dict whose "list" is the Kalai-Smorodinsky pick from the same
        Pareto front (see _ks_pick). The first two return values are identical
        either way, so the existing heuristic's output is unaffected.
    """
    def _out(best, metrics, ks_info=None):
        if ks_config is None:
            return best, metrics
        return best, metrics, ks_info or {"list": best, "fallback": "no_front",
                                          "strict_robust_agree": None, "position": None}

    pool_size = len(candidate_pool)
    if pool_size < N:
        # If pool size is too small, optimization is trivial: return the whole pool
        return _out(candidate_pool, None)
        
    problem = RecommendationListProblem(
        user_idx=user_idx,
        candidate_pool=candidate_pool,
        ncf_scores=ncf_scores,
        dopm_recommender=dopm_recommender,
        serendipity_model=serendipity_model,
        fairness_model=fairness_model,
        user_history=user_history,
        N=N
    )
    
    # 1. Build initial population from P0 variants
    initial_chromosomes = []
    
    # Helper to map actual movie indices back to pool indices
    movie_to_pool_idx = {movie: idx for idx, movie in enumerate(candidate_pool)}
    
    for variant in initial_population_variants:
        # Map movie list to pool indices
        mapped = [movie_to_pool_idx[m] for m in variant if m in movie_to_pool_idx]
        # Pad or truncate to exact list size N
        if len(mapped) < N:
            remaining = list(set(range(pool_size)) - set(mapped))
            mapped += list(np.random.choice(remaining, size=N - len(mapped), replace=False))
        else:
            mapped = mapped[:N]
        initial_chromosomes.append(mapped)
        
    # Fill remaining population randomly
    while len(initial_chromosomes) < pop_size:
        initial_chromosomes.append(list(np.random.choice(pool_size, size=N, replace=False)))
        
    initial_chromosomes = np.array(initial_chromosomes)
    
    # Convert to pymoo Population object
    pop = Population.new("X", initial_chromosomes)
    
    # 2. Setup NSGA2 Algorithm
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=pop,  # Seed with our high-quality PSNR population
        crossover=OrderCrossover(prob=0.9),
        mutation=ReplacementMutation(prob=1.0/N),
        repair=SortByScoreRepair(),
        eliminate_duplicates=True
    )
    
    # 3. Optimize
    res = minimize(
        problem,
        algorithm,
        termination=('n_gen', n_generations),
        seed=42,
        verbose=False
    )
    
    # 4. Extract Pareto frontier and select a balanced recommendation list
    pareto_solutions = res.X
    pareto_fitness = res.F  # Shape: (num_solutions, 3) -> [-DOPM, -Serendipity, -CAPE]
    
    if pareto_solutions is None or len(pareto_solutions) == 0:
        # Fallback to the first P0 variant
        return _out(initial_population_variants[0], None)
        
    # To choose a single "best balanced" solution from the Pareto frontier,
    # we compute the compromise solution using a simple multi-criteria decision making heuristic:
    # We find the solution closest to the ideal point (minimum of each objective).
    #
    # SELECTION_ACC_WEIGHT adds the list's mean NCF relevance as a FOURTH axis of
    # that distance. This is a decision-maker preference applied when picking one
    # operating point off the front -- it is NOT a GA objective: the search, the
    # objectives and the returned Pareto front are all unchanged.
    #
    # Why: the three objectives (DOPM / Serendipity / CAPE) contain no relevance
    # term, so among Pareto-optimal lists the selector was free to drift far from
    # the high-scoring items. That costs ground-truth hits, and the reported
    # Serendipity metric is gated on hits (see evaluation/metrics.py::serendipity),
    # so hits lost there cost serendipity too.
    #
    # Default 0.0 reproduces the previous behaviour exactly.
    selection = pareto_fitness
    if SELECTION_ACC_WEIGHT > 0.0:
        acc = np.array([
            problem.pool_scores[sol.astype(int)].mean() for sol in pareto_solutions
        ], dtype=np.float64).reshape(-1, 1)
        # Negate so that, like every objective above, lower = better.
        selection = np.hstack([pareto_fitness, -acc])

    ideal_point = np.min(selection, axis=0)
    max_point = np.max(selection, axis=0)

    # Avoid division by zero
    range_point = max_point - ideal_point
    range_point = np.where(range_point == 0, 1.0, range_point)

    # Normalized distance to the ideal point
    normalized_fitness = (selection - ideal_point) / range_point
    if SELECTION_ACC_WEIGHT > 0.0:
        weights = np.ones(normalized_fitness.shape[1])
        weights[-1] = SELECTION_ACC_WEIGHT
        normalized_fitness = normalized_fitness * weights
    distances = np.linalg.norm(normalized_fitness, axis=1)
    best_idx = np.argmin(distances)
    
    best_chromosome = pareto_solutions[best_idx].astype(int)
    best_movie_list = [candidate_pool[idx] for idx in best_chromosome]
    
    # Return best list and full Pareto fitness logs for analysis
    pareto_metrics = []
    for f in pareto_fitness:
        pareto_metrics.append({
            "dopm": float(-f[0]),
            "serendipity": float(-f[1]),
            "fairness": float(-f[2]),
        })
    ks_info = None
    if ks_config is not None:
        ks_info = _ks_pick(pareto_metrics, pareto_solutions, candidate_pool, ks_config,
                           best_movie_list)
        ks_info["existing_position"] = int(best_idx)
    return _out(best_movie_list, pareto_metrics, ks_info)


