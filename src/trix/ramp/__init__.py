"""RAMP: Relation-Aware Metamorphic Probing (report Sec. 5.6)."""

from trix.ramp.anchors import Anchor, anchors_from_popqa, calibration_records  # noqa: F401
from trix.ramp.calibration import BetaParams, Calibration, UncalibratedLikelihood, fit_beta  # noqa: F401
from trix.ramp.inference import RampInference, RampResult  # noqa: F401
from trix.ramp.mutate import LLMMutator, Mutator, generate_mutations  # noqa: F401
from trix.ramp.relations import RELATIONS, Relation, known_t, p_t_true  # noqa: F401
from trix.ramp.validate import MutationValidator, NoValidation, Validator, negation_count  # noqa: F401
from trix.ramp.verify import Verifier  # noqa: F401
