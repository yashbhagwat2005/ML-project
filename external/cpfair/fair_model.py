"""
CPFair — official ``fairness_optimisation`` re-ranking model.

Vendored VERBATIM from the authors' released implementation:
    repo    : https://github.com/rahmanidashti/CPFairRecSys  ("[Official Codes]")
    paper   : Naghiaei, Rahmani & Deldjoo, "CPFair: Personalized Consumer and
              Producer Fairness Re-ranking for Recommender Systems", SIGIR 2022
    source  : fair_model.ipynb  ->  def fairness_optimisation(...)

The original lives in a notebook and reads its inputs from module-level globals
(S, Ahelp, Ihelp, U, train_checkins, eval_method, topk, no_user_groups,
no_item_groups). That structure is preserved exactly: the adapter in
``baselines/cpfair.py`` assigns those globals on this module before calling,
which is the same pattern the official FairRec code uses for ``m``/``n``.

TWO DOCUMENTED DEVIATIONS, both mechanical and both required:

  1. ``k`` was hardcoded to 10 inside the function. This project evaluates at
     K = 5..30 and builds lists of length 30, so ``k`` is read from a module
     global instead of being fixed at 10.
  2. ``user_idcg_i`` was hardcoded to 7.137938133620551 — the ideal DCG for
     k = 10. That constant is only correct for k = 10, so it is computed from
     ``k`` instead: sum(1/log2(i+2) for i in range(k)).

Nothing else is changed: the objective, all four fairness modes (N / C / P / CP),
every constraint, and the solver call are byte-for-byte the original.
"""

import math

from mip import Model, xsum, maximize, BINARY

# ---------------------------------------------------------------------------
# Inputs the official code reads from the notebook's global scope. The adapter
# assigns these before calling fairness_optimisation().
# ---------------------------------------------------------------------------
S = None                 # (users x topk) relevance scores of the candidate list
Ahelp = None             # (users x topk) 1/log2(rank+2) gain if item is relevant
Ihelp = None             # (users x topk x item_groups) group membership indicator
U = None                 # (users x user_groups) user-group membership indicator
train_checkins = None    # {user_idx -> list of training items} (for recall)
eval_method = None       # object exposing .total_users
topk = None              # candidate list length fed to the optimiser
no_user_groups = None    # number of user groups (2: active / inactive)
no_item_groups = None    # number of item groups (2: shorthead / longtail)
K_RECOMMEND = None       # size of the output list  (DEVIATION 1: was hardcoded k = 10)


def fairness_optimisation(fairness='N', uepsilon=0.000005, iepsilon = 0.0000005):
  print(f"Runing fairness optimisation on '{fairness}', {format(uepsilon, 'f')}, {format(iepsilon, 'f')}")
  # V1: No. of users
  # V2: No. of top items (topk)
  # V3: No. of user groups
  # V4: no. og item groups
  V1, V2, V3, V4 = set(range(eval_method.total_users)), set(range(topk)), set(range(no_user_groups)), set(range(no_item_groups))

  # initiate model
  model = Model()

  # W is a matrix (size: user * top items) to be learned by model
  #W = [[model.add_var(var_type=BINARY) for j in V2] for i in V1]
  W = [[model.add_var() for j in V2] for i in V1]
  user_dcg = [model.add_var() for i in V1] 
  user_ndcg = [model.add_var() for i in V1] 
  group_ndcg_v = [model.add_var() for k in V3]
  item_group = [model.add_var() for k in V4]

  user_precision=[model.add_var() for i in V1] 
  group_precision=[model.add_var() for k in V3]

  user_recall=[model.add_var() for i in V1] 
  group_recall= [model.add_var() for k in V3]

  if fairness == 'N':
    ### No Fairness ###
    model.objective = maximize(xsum((S[i][j] * W[i][j]) for i in V1 for j in V2))
  elif fairness == 'C':
    ### C-Fairness: NDCG_Best: group_ndcg_v[1] - group_ndcg_v[0] ###
    model.objective = maximize(xsum((S[i][j] * W[i][j]) for i in V1 for j in V2) - uepsilon * (group_ndcg_v[1] - group_ndcg_v[0]))
  elif fairness == 'P':
    model.objective = maximize(xsum((S[i][j] * W[i][j]) for i in V1 for j in V2) - iepsilon * (item_group[0] - item_group[1]))
  elif fairness == 'CP':
    model.objective = maximize(xsum((S[i][j] * W[i][j]) for i in V1 for j in V2) - uepsilon * (group_ndcg_v[1] - group_ndcg_v[0]) - iepsilon * (item_group[0] - item_group[1]))

  # first constraint: the number of 1 in W should be equal to top-k, recommending top-k best items
  # DEVIATION 1: was 'k = 10'. Kept as a local assignment in the same place so
  # the original scoping is preserved (k is rebound by the 'for k in V3/V4'
  # loops further down); only the value's source changes.
  k = K_RECOMMEND
  for i in V1:
      model += xsum(W[i][j] for j in V2) == k

  for i in V1:
    # DEVIATION 2: was 'user_idcg_i = 7.137938133620551' (IDCG for k=10 only).
    user_idcg_i = sum(1.0 / math.log2(rank + 2) for rank in range(k))
      
    model += user_dcg[i] == xsum((W[i][j] * Ahelp[i][j]) for j in V2) 
    model += user_ndcg[i] == user_dcg[i] / user_idcg_i
    
    model += user_precision[i]==xsum((W[i][j] * Ahelp[i][j]) for j in V2) / k
    model += user_recall[i]==xsum((W[i][j] * Ahelp[i][j]) for j in V2) / len(train_checkins[i])

  for k in V3:
    model += group_ndcg_v[k] == xsum(user_dcg[i] * U[i][k] for i in V1)
    model += group_precision[k] == xsum(user_precision[i] * U[i][k] for i in V1)
    model += group_recall[k] == xsum(user_recall[i] * U[i][k] for i in V1)

  for k in V4:
    model += item_group[k]== xsum(W[i][j] * Ihelp[i][j][k] for i in V1 for j in V2)

  for i in V1:
    for j in V2:
      model += W[i][j] <= 1
  # optimizing
  model.optimize()

  return W, item_group
