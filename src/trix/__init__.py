"""TRIX: Detecting consistent hallucinations from claim-specific interactions
across prompt families and models.

Two instruments share one principle, "genuine knowledge is additive;
hallucination is interaction":

* TRIX-L (``trix.trix_l``): scores a fixed answer by forced decoding across a
  grid of prompt families x scorer models, removes the expected main effects
  (claim ease, prompt difficulty, model behaviour, family x model bias) with a
  robust fit, and uses the claim-specific residual as the hallucination signal.
* RAMP (``trix.ramp``): relation-aware metamorphic probing. Typed mutations
  (EQ / NEG / CON / ENT) are validated with NLI, verified by several models in
  both polarities, and combined with anchor-calibrated likelihoods into
  P(claim is false) and an incoherence score.

``trix.fusion`` stacks both and ``trix.conformal`` sets a risk-controlled
flagging threshold.
"""

__version__ = "0.1.0"

from trix.types import Claim, Cell, Mutation, Prompt, QAItem, VerifyObs  # noqa: F401
