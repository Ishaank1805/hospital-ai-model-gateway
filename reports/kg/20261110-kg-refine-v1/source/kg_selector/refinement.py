"""Fixed independent-study policies. Inputs contain no task labels or answers."""
import re

from .selection import select_spans

POLICIES = {
    "uniform65": {"terminology": .65, "broad": .65, "other": .65, "blocks": False},
    "uniform70": {"terminology": .70, "broad": .70, "other": .70, "blocks": False},
    "intent85": {"terminology": .35, "broad": .85, "other": .65, "blocks": False},
    "intent90": {"terminology": .35, "broad": .90, "other": .60, "blocks": False},
    "blocks70": {"terminology": .70, "broad": .70, "other": .70, "blocks": True},
    "intent90_blocks": {"terminology": .35, "broad": .90, "other": .60, "blocks": True},
}
_TERM = re.compile(r"\b(?:stands?\s+for|abbreviat\w*|acronym\w*|expand\w*|meaning\s+of)\b", re.I)
_BROAD = re.compile(r"\b(?:diagnos\w*|cause\w*|causal|underlying|relation(?:ship)?s?|reason\w*|explain\w*|why|summari[sz]\w*|overview)\b|\bmost\s+likely\b|\b(?:primary|main)\s+condition\b", re.I)
_CONTINUATION = re.compile(r"^(?:he|she|it|this|that|these|those|they|his|her|its|their|subsequently|later|then|afterwards|following\s+this)\b|^(?:on\s+)?(?:day\s+\d+|\d{4}-\d{2}-\d{2}|\d{1,2}/\d{1,2}/\d{2,4})\b", re.I)


def query_intent(question):
    # shortcut: fixed English cues; evaluate paraphrases/languages before deploying more broadly.
    if _TERM.search(question):
        return "terminology"
    return "broad" if _BROAD.search(question) else "other"


def select_refined(note, spans, scores, question, count_tokens, policy, required=()):
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy}")
    spec = POLICIES[policy]
    intent = query_intent(question)
    fraction = spec[intent]
    result = select_spans(note, spans, scores, count_tokens, fraction, required=required)
    result.update({"policy": policy, "query_intent": intent, "fraction": fraction})
    if not spec["blocks"] or required or not spans:
        return result

    continuations = []
    for start, end in spans:
        text = re.sub(r"^[-*•]\s*", "", note[start:end].strip())
        continuations.append(bool(_CONTINUATION.search(text)))
    chosen = set()
    for i in sorted(range(len(spans)), key=lambda j: (-scores[j], j)):
        block = {i}
        if i > 0 and continuations[i]:
            block.add(i-1)
        if i+1 < len(spans) and continuations[i+1]:
            block.add(i+1)
        if block <= chosen:
            continue
        trial = chosen | block
        context = "\n".join(note[spans[j][0]:spans[j][1]] for j in sorted(trial))
        if not chosen or count_tokens(context) <= result["budget"]:
            chosen = trial
    kept = [list(spans[i]) for i in sorted(chosen)]
    context = "\n".join(note[s:e] for s, e in kept)
    result.update({"context": context, "spans": kept, "tokens": count_tokens(context),
                   "over_budget": count_tokens(context) > result["budget"]})
    return result
