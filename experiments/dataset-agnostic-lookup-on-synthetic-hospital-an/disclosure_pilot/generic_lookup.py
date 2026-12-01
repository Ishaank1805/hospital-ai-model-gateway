"""Dataset-agnostic on-site lookup: no section names, schemas or dataset rules.
Split every document into lines, tag each with the first date in its document (else its document number),
score lines by IDF-weighted overlap with the question and option words, and return the best lines within
a character budget. Only these lines are added to the cloud request."""
import math
import re
from collections import Counter

SEP = "\n\n-------------- NEW DOCUMENT --------------\n\n"
WORD = re.compile(r"[a-z][a-z0-9-]{2,}")
DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{1,2}[./]\d{1,2}[./]\d{2,4})\b")
STOP = set("""the and for with was were that this from have has had which what when where who whom whose not are
is be been being of to in on at by as an or it its into than then there their they them these those such
patient patients following following? does did do which following one most more less about after before
during over under between mrs mr ms""".split())


def units(documents):
    out = []
    for k, doc in enumerate(documents.split(SEP)):
        date = DATE.search(doc[:300])
        tag = date[1] if date else f"doc {k + 1}"
        buf = ""
        for line in doc.splitlines():
            line = " ".join(line.split())
            if not line:
                continue
            buf = f"{buf} {line}".strip()
            if len(buf) >= 60 and not buf.endswith(":"):  # keep a "LABEL:" line with the text that follows
                out.append((tag, buf)); buf = ""
        if buf:
            out.append((tag, buf))
    return out


def _rank(us, idf, query, allowed):
    return sorted(((sum(idf.get(w, 0) for w in query & set(WORD.findall(u.lower()))), i)
                   for i, (t, u) in enumerate(us) if i in allowed), reverse=True)


def lookup(documents, question, options="", budget=400):
    """Two generic hops. Hop 1: best lines for the question. Hop 2: best lines from documents tagged with a
    date that hop-1 lines mention (follows a cross-reference to another encounter). Identical lines kept once."""
    us = units(documents)
    df = Counter(w for _, u in us for w in set(WORD.findall(u.lower())))
    idf = {w: math.log((1 + len(us)) / (1 + c)) for w, c in df.items()}
    query = {w for w in WORD.findall(question.lower()) if w not in STOP}  # options excluded: often chart text
    picked, seen, used = [], set(), 0

    def take(ranked, cap):
        nonlocal used
        for s, i in ranked:
            if s <= 0:
                break
            tag, u = us[i]
            if u in seen:
                continue
            line = f"[{tag}] {u[:240]}"
            if used + len(line) + 1 > cap:
                continue
            picked.append((i, line)); seen.add(u); used += len(line) + 1

    everything = set(range(len(us)))

    def follow(cap):
        mentioned = {d for _, line in picked for d in DATE.findall(line.split("] ", 1)[1])}
        take(_rank(us, idf, query, {i for i, (t, _) in enumerate(us) if t in mentioned}), cap)

    take(_rank(us, idf, query, everything), budget // 2)
    follow(3 * budget // 4)
    take(_rank(us, idf, query, everything), 3 * budget // 4)
    follow(budget)
    take(_rank(us, idf, query, everything), budget)
    return "\n".join(line for _, line in sorted(picked))
