"""NLI models used to validate mutations and to compare answers in baselines."""

from __future__ import annotations

from abc import ABC, abstractmethod

from trix.utils import batched

LABELS = ("entailment", "neutral", "contradiction")


class NLIModel(ABC):
    @abstractmethod
    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        """Return {entailment, neutral, contradiction} probabilities per (premise, hypothesis)."""

    def entail(self, premise: str, hypothesis: str) -> float:
        return self.predict([(premise, hypothesis)])[0]["entailment"]

    def contradict(self, premise: str, hypothesis: str) -> float:
        return self.predict([(premise, hypothesis)])[0]["contradiction"]

    def equivalent(self, a: str, b: str, threshold: float = 0.5) -> bool:
        ab, ba = self.predict([(a, b), (b, a)])
        return ab["entailment"] > threshold and ba["entailment"] > threshold


class HFNLI(NLIModel):
    """DeBERTa-MNLI (default ``microsoft/deberta-large-mnli``)."""

    def __init__(self, model_id: str = "microsoft/deberta-large-mnli", device: str | None = None, batch_size: int = 32):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(self.device).eval()
        self.batch_size = batch_size
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.index = {lab: next(i for i, v in id2label.items() if v.startswith(lab[:4])) for lab in LABELS}

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        torch = self.torch
        out: list[dict[str, float]] = []
        for batch in batched(pairs, self.batch_size):
            enc = self.tok(
                [p for p, _ in batch], [h for _, h in batch], return_tensors="pt", padding=True, truncation=True
            ).to(self.device)
            with torch.no_grad():
                probs = torch.softmax(self.model(**enc).logits.float(), dim=-1).cpu()
            for row in probs:
                out.append({lab: float(row[idx]) for lab, idx in self.index.items()})
        return out


class LexicalNLI(NLIModel):
    """Crude dependency-free fallback (token overlap + negation parity). Only
    for smoke tests; do not use for reported numbers."""

    def predict(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        from trix.ramp.validate import negation_count

        res = []
        for p, h in pairs:
            tp = set(p.lower().replace(".", "").split())
            th = set(h.lower().replace(".", "").split())
            overlap = len(tp & th) / max(1, len(th))
            flipped = (negation_count(p) - negation_count(h)) % 2 == 1
            if flipped:
                res.append({"entailment": 0.05, "neutral": 0.15, "contradiction": 0.8 * overlap + 0.05})
            else:
                res.append({"entailment": 0.9 * overlap, "neutral": 1 - 0.9 * overlap, "contradiction": 0.0})
        return res
