"""Typed logical relations between a base claim b (truth Z) and a mutation s
(truth t), report Table 4.

    EQ   synonym / paraphrase      t = Z
    NEG  exact negation            t = not Z
    CON  contrary                  Z => not t ; if Z is false, t unknown (rho)
    ENT  weaker claim (ENT-up)     Z => t     ; if Z is false, t unknown (rho')

MetaQA scores CON as if it were NEG; the ``con_as_neg`` switch reproduces
that for ablation E4.
"""

from __future__ import annotations

import math
from enum import Enum


class Relation(str, Enum):
    EQ = "EQ"
    NEG = "NEG"
    CON = "CON"
    ENT = "ENT"


RELATIONS = [r.value for r in Relation]


def p_t_true(relation: str, z_true: bool, rho: float = 0.5, rho_ent: float = 0.5, noise: float = 0.0,
             con_as_neg: bool = False) -> float:
    """P(t = true | Z, relation). ``noise`` models residual mutation errors."""
    if con_as_neg and relation == Relation.CON:
        relation = Relation.NEG
    if relation == Relation.EQ:
        p = 1.0 if z_true else 0.0
    elif relation == Relation.NEG:
        p = 0.0 if z_true else 1.0
    elif relation == Relation.CON:
        p = 0.0 if z_true else rho
    elif relation == Relation.ENT:
        p = 1.0 if z_true else rho_ent
    else:
        raise ValueError(f"unknown relation {relation!r}")
    return noise + (1.0 - 2.0 * noise) * p


def log_p_t(relation: str, z_true: bool, t_true: bool, **kw) -> float:
    p = p_t_true(relation, z_true, **kw)
    p = p if t_true else 1.0 - p
    return math.log(p) if p > 0 else -math.inf


def known_t(relation: str, z_true: bool) -> bool | None:
    """Truth of the mutation when it is determined by Z (used for anchors)."""
    if relation == Relation.EQ:
        return z_true
    if relation == Relation.NEG:
        return not z_true
    if relation == Relation.CON:
        return False if z_true else None
    if relation == Relation.ENT:
        return True if z_true else None
    raise ValueError(relation)
