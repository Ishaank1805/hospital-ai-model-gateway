import pytest

from clinical_gateway.contracts import Span
from clinical_gateway.metrics import span_metrics


def test_duplicate_overlaps_do_not_inflate_true_positives():
    metrics = span_metrics([Span(0, 4), Span(2, 6)], [Span(2, 8)], 10)
    assert metrics["precision"] == pytest.approx(4 / 6)
    assert metrics["recall"] == pytest.approx(4 / 6)


def test_empty_gold_penalizes_false_positives():
    assert span_metrics([Span(0, 2)], [], 3)["f1"] == 0
    assert span_metrics([], [], 3)["f1"] == 1
    assert span_metrics([], [Span(0, 1)], 3)["recall"] == 0


def test_out_of_bounds_annotations_are_rejected():
    with pytest.raises(ValueError):
        span_metrics([Span(1, 9)], [], 3)
    with pytest.raises(ValueError):
        Span(-1, 2)
