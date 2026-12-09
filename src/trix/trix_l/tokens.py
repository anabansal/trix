"""Token-level TRIX-L (report Sec. 5.5, last paragraph).

The same decomposition is run per claim on a (token x cell) matrix built from
the forced-decoding families: rows are answer tokens, columns are (prompt,
model) cells. A two-way median polish removes the token effect (some tokens
are just hard) and the cell effect (some prompts/models are just low); the
per-token residual energy highlights suspect spans. Named entities and
numbers are scored at their first token.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from trix.types import Cell
from trix.utils import mad_scale

_SPAN = re.compile(r"\b(?:[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*|\d[\d,.\-/]*)")


@dataclass
class TokenMap:
    claim_id: str
    tokens: list[str]
    scores: list[float]  # per-token interaction energy (robust z units)
    offsets: list[tuple[int, int]]

    def spans(self, text: str, threshold: float = 2.0) -> list[tuple[int, int, float]]:
        """Entity / number spans scored at their first token; returns (start, end, score)."""
        out = []
        for m in _SPAN.finditer(text):
            first = next((i for i, (s, e) in enumerate(self.offsets) if e > m.start()), None)
            if first is None:
                continue
            if self.scores[first] >= threshold:
                out.append((m.start(), m.end(), self.scores[first]))
        return out


def median_polish_2d(x: np.ndarray, iters: int = 20) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Classic Tukey median polish with NaNs allowed. Returns row, col, residual, overall."""
    r = x.copy()
    row = np.zeros(r.shape[0])
    col = np.zeros(r.shape[1])
    overall = 0.0
    for _ in range(iters):
        rm = np.nanmedian(r, axis=1)
        rm = np.where(np.isnan(rm), 0.0, rm)
        r -= rm[:, None]
        row += rm
        shift = np.median(col)
        col -= shift
        overall += shift
        cm = np.nanmedian(r, axis=0)
        cm = np.where(np.isnan(cm), 0.0, cm)
        r -= cm[None, :]
        col += cm
        shift = np.median(row)
        row -= shift
        overall += shift
    return row, col, r, overall


def token_map(cells: list[Cell], claim_id: str, families: set[str] | None = None) -> TokenMap | None:
    use = [c for c in cells if c.claim_id == claim_id and c.token_logprobs and (families is None or c.family in families)]
    if not use:
        return None
    # Only cells that force-decode the same answer string share token positions.
    ref = max({tuple(c.tokens or []) for c in use}, key=lambda t: sum(1 for c in use if tuple(c.tokens or []) == t))
    use = [c for c in use if tuple(c.tokens or []) == ref]
    T = len(ref)
    if T == 0:
        return None
    mat = np.full((T, len(use)), np.nan)
    for j, c in enumerate(use):
        lp = np.asarray(c.token_logprobs, dtype=float)[:T]
        mat[: len(lp), j] = lp
    _, _, resid, _ = median_polish_2d(mat)
    s = mad_scale(resid.ravel())
    scores = np.sqrt(np.nanmean((resid / s) ** 2, axis=1))
    offsets, pos = [], 0
    for t in ref:
        offsets.append((pos, pos + len(t)))
        pos += len(t)
    return TokenMap(claim_id=claim_id, tokens=list(ref), scores=[float(v) for v in scores], offsets=offsets)
