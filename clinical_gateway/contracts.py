from dataclasses import dataclass, field


@dataclass(frozen=True, order=True)
class Span:
    start: int
    end: int
    label: str = "EVIDENCE"

    def __post_init__(self):
        if type(self.start) is not int or type(self.end) is not int or not 0 <= self.start < self.end:
            raise ValueError("Spans require integer offsets with 0 <= start < end")


@dataclass
class PrivacyResult:
    text: str
    spans: list[Span]
    method: str
    metadata: dict = field(default_factory=dict)


@dataclass
class SelectionResult:
    text: str
    spans: list[Span]
    scores: list[float]
    method: str
    token_count: int
    metadata: dict = field(default_factory=dict)


def validate_spans(spans: list[Span], text_length: int):
    if text_length < 0 or any(span.end > text_length for span in spans):
        raise ValueError("Span outside source text")
