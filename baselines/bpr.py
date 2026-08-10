"""BPR (BPR-MF) baseline over SELFRec's official implementation.

    paper : Rendle, Freudenthaler, Gantner & Schmidt-Thieme, "BPR: Bayesian
            Personalized Ranking from Implicit Feedback", UAI 2009.
    code  : https://github.com/Coder-Yu/SELFRec -- ``model/graph/MF.py``

SELFRec names this model ``MF``, but it is BPR-MF: free user/item embeddings
trained with the **pairwise BPR loss** (``util/loss_torch.bpr_loss``) over
triples drawn by ``util/sampler.next_batch_pairwise``, plus L2 regularisation.
That is exactly Rendle et al.'s objective applied to matrix factorisation, and
it is what the literature means by the "BPR" baseline. The original paper ships
no reference implementation.

The vendored file is unmodified apart from the single ``.cuda()`` ->
``.to(DEVICE)`` device patch applied to every SELFRec model here (see
``external/selfrec/util/device.py``).

Like LightGCN, this is a **learner**, not a re-ranker: it trains its own
embeddings from the interaction graph and ranks the full catalogue, so it takes
no ``base_scores``.
"""

from __future__ import annotations

from ._official import official_imports
from .selfrec_adapter import SELFREC_DIR, SelfRecAdapter, SelfRecConf


class BPR(SelfRecAdapter):
    name = "BPR"
    model_key = "MF"          # SELFRec's config section name for this model

    def _build_model(self, conf: SelfRecConf, training_set: list, test_set: list):
        with official_imports(SELFREC_DIR):
            from model.graph.MF import MF as OfficialBPRMF

            return OfficialBPRMF(conf, training_set, test_set)
