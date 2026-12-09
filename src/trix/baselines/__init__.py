"""Baselines (report Sec. 6.2).

Implemented: token log-probability, P(True), LLM-as-judge, semantic entropy,
SelfCheckGPT-NLI, cross-model disagreement, SAC3, Verify-when-Uncertain and
MetaQA. Not implemented here (use the authors' code and add the scores to a
run's ``baselines.jsonl``): EPR, token variance, LOS-Net, BTProp, full CCP,
TPA and the FActScore pipeline.
"""

from trix.baselines.base import Baseline  # noqa: F401
from trix.baselines.consistency import (  # noqa: F401
    SAC3,
    CrossModelDisagreement,
    SelfCheckNLI,
    SemanticEntropy,
    VerifyWhenUncertain,
)
from trix.baselines.metaqa import MetaQA, metaqa_from_obs  # noqa: F401
from trix.baselines.probability import LLMJudge, PTrue, TokenLogProb, token_logprob_from_cells  # noqa: F401
