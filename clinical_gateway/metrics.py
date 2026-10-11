"""Character-union and exact-span metrics with explicit empty-gold semantics."""
from .contracts import Span, validate_spans


def span_metrics(predicted: list[Span], gold: list[Span], text_length: int) -> dict:
    validate_spans(predicted, text_length)
    validate_spans(gold, text_length)
    pred = {i for span in predicted for i in range(span.start, span.end)}
    truth = {i for span in gold for i in range(span.start, span.end)}
    tp = len(pred & truth)
    precision = tp / len(pred) if pred else float(not truth)
    recall = tp / len(truth) if truth else 1.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "tp_chars": tp, "fp_chars": len(pred - truth), "fn_chars": len(truth - pred)}


def exact_span_metrics(predicted: list[Span], gold: list[Span]) -> dict:
    pred = {(s.start, s.end) for s in predicted}
    truth = {(s.start, s.end) for s in gold}
    tp = len(pred & truth)
    precision = tp / len(pred) if pred else float(not truth)
    recall = tp / len(truth) if truth else 1.0
    return {"precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0}
