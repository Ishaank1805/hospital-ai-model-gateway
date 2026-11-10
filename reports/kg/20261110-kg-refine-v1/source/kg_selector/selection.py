"""Pure selection policy. No answer, task label, or reference evidence is an input."""
from __future__ import annotations

import math
import re
from collections import Counter

STOP = set("a an the of to in is was were are and or for with on at by from as it this that patient what which how why when did does do has have had can could would should my i me please show tell all current currently".split())

HEADINGS = {
    "medicine": r"(?:discharge )?(?:medications?|medicines?|prescriptions?)",
    "lab": r"(?:laboratory(?: results| findings)?|labs?|lab results|investigations)",
    "diagnosis": r"(?:discharge |final |primary )?diagnos(?:is|es)",
    "history": r"(?:past medical |patient |medical |family |social )?history",
    "symptom": r"(?:presenting )?(?:symptoms?|chief complaints?)",
    "vitals": r"(?:vital signs?|vitals)",
    "demographics": r"(?:patient information|demographics)",
    "discharge": r"discharge (?:instructions|plan|summary)",
    "comorbidity": r"comorbidit(?:y|ies)",
    "comment": r"(?:comments?|clinical notes?)",
    "recommended_labs": r"(?:recommended_labs|recommended labs|recommended tests)",
}


def category_indices(note, spans, categories):
    """Use explicit note headings, without generating or guessing record labels."""
    hits = set()
    active = None
    cursor = 0
    for i, (start, end) in enumerate(spans):
        for line in note[cursor:end].splitlines():
            stripped = line.strip().strip("#* ")
            matched = next((cat for cat, pat in HEADINGS.items()
                            if re.fullmatch(pat + r"\s*:?", stripped, re.I)
                            or re.match(pat + r"\s*:", stripped, re.I)), None)
            if matched:
                active = matched
            elif (stripped.endswith(":") and len(stripped.split()) <= 7) or stripped.lower() in {
                "hospital course", "assessment", "plan", "physical examination", "follow-up", "summary"
            }:
                active = None
        if active in categories:
            hits.add(i)
        cursor = end
    return sorted(hits)


def words(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in STOP]


def lexical_scores(texts, question):
    """IDF-weighted query coverage, computed within this record only."""
    tokens = [set(words(t)) for t in texts]
    query = set(words(question))
    df = Counter(w for row in tokens for w in row)
    weights = {w: math.log(1 + len(texts) / (1 + df[w])) for w in query}
    denom = sum(weights.values()) or 1
    return [sum(weights[w] for w in query & row) / denom for row in tokens]


def graph_weights(seeds, neighbors, depth=2, max_neighbors=32):
    """Bound fan-out and discount longer paths; keep confidence of the best path."""
    best = dict(seeds)
    frontier = dict(seeds)
    for _ in range(depth):
        following = {}
        for cui, weight in sorted(frontier.items()):
            # shortcut: cap by CUI order; rank neighbors semantically if development shows lost graph recall.
            for neighbor in sorted(set(neighbors(cui)))[:max_neighbors]:
                value = weight * 0.65
                if value > best.get(neighbor, 0):
                    best[neighbor] = value
                    following[neighbor] = value
        frontier = following
    return best


def rank_scores(direct, lexical, graph, use_graph=True):
    # Keep the graph's contribution explicit so the evaluation can ablate it.
    return [0.5 * max(0., d) + 0.25 * l + (0.25 * g if use_graph else 0.)
            for d, l, g in zip(direct, lexical, graph)]


def select_spans(note, spans, scores, count_tokens, fraction=0.45, relative_threshold=0.0,
                 required=()):
    """Choose whole source spans under a token budget, then restore source order.

    The best span is kept even when it alone exceeds the budget. No sentence is
    truncated, so dates, values, units, negation and laterality stay together.
    """
    if not 0 < fraction <= 1 or not 0 <= relative_threshold <= 1:
        raise ValueError("invalid fraction or threshold")
    if len(spans) != len(scores):
        raise ValueError("spans and scores must have equal length")
    if not spans:
        return {"context": note, "spans": [[0, len(note)]] if note else [], "fallback": "no_sentences"}
    if any(not 0 <= s < e <= len(note) for s, e in spans):
        raise ValueError("invalid source span")
    if any(not math.isfinite(v) for v in scores):
        raise ValueError("non-finite score")
    order = sorted(range(len(spans)), key=lambda i: (-scores[i], i))
    budget = max(1, int(count_tokens(note) * fraction))
    if any(not 0 <= i < len(spans) for i in required):
        raise ValueError("invalid required span index")
    chosen = sorted(set(required))
    # Required spans represent a pure broad request: don't disclose other categories to fill its budget.
    if chosen:
        order = []
    for i in order:
        if i in chosen:
            continue
        if chosen and scores[i] < scores[order[0]] * relative_threshold:
            continue
        trial = sorted(chosen + [i])
        context = "\n".join(note[spans[j][0]:spans[j][1]] for j in trial)
        if not chosen or count_tokens(context) <= budget:
            chosen = trial
    kept = [list(spans[i]) for i in sorted(chosen)]
    context = "\n".join(note[s:e] for s, e in kept)
    return {"context": context, "spans": kept, "fallback": None,
            "tokens": count_tokens(context), "budget": budget,
            "over_budget": count_tokens(context) > budget}
