"""Round 2 of the draft-conditioned disclosure study (docs/prereg_draft_retrieval.md, "Round 2").

  quotes   the local model copies the sentences that decide between its own candidates; matched record sentences
           go first, the rest of the budget is filled from the draft-query BM25 ranking (flat format, as C-draft)
  context  the draft-query BM25 ranking, but each chosen sentence brings its document's first sentence and its
           neighbours, and documents stay separated (structure-preserving format)

Both are compared with C-draft@s from the main study at the same share s. Drafts are the main study's, reused.
"""
import json, math, re
from collections import Counter
from pathlib import Path

import lh_common as L
import draft_retrieval as DR

ROOT = Path(__file__).resolve().parents[1]
MAIN = ROOT / "reports/draft-retrieval/main"
QUOTE_TOKENS = 250
MATCH_MIN = 0.6
QUOTE_SYSTEM = ("You assist a clinician inside the hospital. Read the patient's documents, the clinician's question and "
                "the candidate answers. Copy, word for word, every sentence from the documents that helps decide between "
                "the candidates. One sentence per line. No commentary.")


def bm25_order(documents, query, k1=1.5, b=0.75):
    """Sentences and their ranking, exactly as lh_common.bm25_cut ranks them."""
    sents = L.C.split_sentences(documents)
    toks = [L._tokens(t) for _, _, t in sents]
    n, avg = len(sents), sum(len(t) for t in toks) / len(sents) or 1.0
    df = Counter(w for t in toks for w in set(t))
    q = set(L._tokens(query))
    scores = []
    for i, t in enumerate(toks):
        tf = Counter(t)
        scores.append((sum(math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(t) / avg))
                           for w in q if w in tf), i))
    return sents, [i for _, i in sorted(scores, key=lambda x: (-x[0], x[1]))], toks


def fill(sents, order, share, units=lambda i: [i]):
    """Greedy fill in `order` until `share` of the words is reached (the same stopping rule as bm25_cut)."""
    budget = share * sum(len(t.split()) for _, _, t in sents)
    keep, words = set(), 0
    for i in order:
        if words >= budget:
            break
        for j in units(i):
            if j not in keep:
                keep.add(j); words += len(sents[j][2].split())
    return keep


def flat(sents, keep):
    return " ".join(sents[i][2] for i in sorted(keep))


def structured(documents, sents, keep):
    """Kept sentences grouped by document, gaps marked with [...], documents separated as in the whole record."""
    bounds = [m.start() for m in re.finditer(re.escape(L.SEPARATOR), documents)]
    doc = lambda i: sum(sents[i][0] > p for p in bounds)
    out, cur, prev = [], None, None
    for i in sorted(keep):
        if doc(i) != cur:
            out.append([]); cur = doc(i); prev = None
        out[-1].append(("" if prev is None else " " if i == prev + 1 else " [...] ") + sents[i][2]); prev = i
    return L.SEPARATOR.join("".join(p) for p in out)


def context_units(documents, sents):
    bounds = [m.start() for m in re.finditer(re.escape(L.SEPARATOR), documents)]
    doc = [sum(s > p for p in bounds) for s, _, _ in sents]
    first = {}
    for i, d in enumerate(doc):
        first.setdefault(d, i)
    return lambda i: [j for j in (first[doc[i]], i - 1, i, i + 1) if 0 <= j < len(sents) and doc[j] == doc[i]]


def match_quotes(text, toks):
    """Record sentences that the local model quoted: best token overlap with each quoted line, at least MATCH_MIN."""
    out = []
    for line in text.splitlines():
        qt = set(L._tokens(re.sub(r"^\s*(\d+[.)]|[-*•])\s*", "", line)))
        if len(qt) < 3:
            continue
        j, best = max(((j, len(qt & set(t)) / len(qt)) for j, t in enumerate(toks)), key=lambda x: x[1])
        if best >= MATCH_MIN and j not in out:
            out.append(j)
    return out


def run(stage, items, out, Engine):
    read = lambda f: {json.loads(l)["key"]: json.loads(l) for l in open(MAIN / f)}
    drafts, main_cloud = read("drafts.jsonl"), read("cloud.jsonl")
    query = {it["id"]: it["question"] + "\n" + drafts[it["id"]]["text"] for it in items}
    ranked = {it["id"]: bm25_order(it["documents"], query[it["id"]]) for it in items}
    for it in items[:20]:  # self-check: plain fill reproduces the main study's cut exactly
        sents, order, _ = ranked[it["id"]]
        assert flat(sents, fill(sents, order, DR.PRIMARY)) == L.bm25_cut(it["documents"], query[it["id"]], DR.PRIMARY), it["id"]

    payload, extra = {}, {}
    if stage == "quotes":
        local = Engine(DR.LOCAL, "float16"); print(json.dumps(local.identity), flush=True)
        quotes = DR.generate(local, [(it["id"], [{"role": "system", "content": QUOTE_SYSTEM}, {"role": "user", "content":
                                     f"Patient documents:\n{it['documents']}\n\nQuestion: {it['question']}\n\nCandidate answers:\n{drafts[it['id']]['text']}"}],
                                      QUOTE_TOKENS) for it in items], out / "quotes.jsonl", "local/quotes")
        del local; DR.free()
        for it in items:
            sents, order, toks = ranked[it["id"]]
            m = match_quotes(quotes[it["id"]]["text"], toks)
            extra[it["id"]] = {"quote_lines": len(quotes[it["id"]]["text"].splitlines()), "matched": len(m),
                               "quote_share": sum(len(sents[j][2].split()) for j in m) / sum(len(t.split()) for _, _, t in sents)}
            prio = m + [i for i in order if i not in set(m)]
            for s in DR.SHARES:
                payload[(it["id"], f"C-quote@{s:g}")] = flat(sents, fill(sents, prio, s))
    else:
        for it in items:
            sents, order, _ = ranked[it["id"]]
            units = context_units(it["documents"], sents)
            for s in DR.SHARES:
                payload[(it["id"], f"C-ctx@{s:g}")] = structured(it["documents"], sents, fill(sents, order, s, units))

    cloud = Engine(DR.CLOUD, "float16"); print(json.dumps(cloud.identity), flush=True)
    byid = {it["id"]: it for it in items}
    ans = DR.generate(cloud, [(f"{i}|{c}", L.qa_messages(p, byid[i]), DR.ANSWER_TOKENS) for (i, c), p in payload.items()],
                      out / "cloud.jsonl", "cloud")
    del cloud; DR.free()

    code = "quote" if stage == "quotes" else "ctx"
    ok = lambda r, it: float(L.choice(r["text"]) == DR.letter_of(it))
    summary = {"stage": stage, "n": len(items), "conditions": {}}
    print("\n| Condition | Letter acc [95% CI] | Evidence recall | Words sent | vs C-draft same share [95% CI] | vs C-whole [95% CI] |\n|---|---|---:|---:|---|---|")
    for s in DR.SHARES:
        c, ref = f"C-{code}@{s:g}", f"C-draft@{s:g}"
        rows = [{"patient_id": it["patient_id"], "acc": ok(ans[f"{it['id']}|{c}"], it), "ref": ok(main_cloud[f"{it['id']}|{ref}"], it),
                 "whole": ok(main_cloud[f"{it['id']}|C-whole"], it),
                 "ev": L.evidence_recall(it["evidence"], payload[(it["id"], c)]),
                 "sent": L.disclosure(it["documents"], payload[(it["id"], c)])[0]} for it in items]
        ev = [r["ev"] for r in rows if r["ev"] is not None]
        v = {"letter": sum(r["acc"] for r in rows) / len(rows),
             "letter_ci": DR.mean_ci([{"patient_id": r["patient_id"], "loss": r["acc"]} for r in rows]),
             "evidence": sum(ev) / len(ev), "words_sent": sum(r["sent"] for r in rows) / len(rows),
             "minus_draft": DR.mean_ci([{"patient_id": r["patient_id"], "loss": r["acc"] - r["ref"]} for r in rows]),
             "minus_whole": DR.mean_ci([{"patient_id": r["patient_id"], "loss": r["acc"] - r["whole"]} for r in rows])}
        summary["conditions"][c] = v
        f = lambda x: f"{x[0]:+.4f} [{x[1]:+.4f}, {x[2]:+.4f}]"
        print(f"| {c} | {v['letter']:.3f} [{v['letter_ci'][1]:.3f}, {v['letter_ci'][2]:.3f}] | {v['evidence']:.3f} | "
              f"{v['words_sent']:.3f} | {f(v['minus_draft'])} | {f(v['minus_whole'])} |")
    p = summary["conditions"][f"C-{code}@{DR.PRIMARY:g}"]["minus_draft"]
    summary["H_primary"] = {"diff_ci": p, "verdict": "BETTER" if p[1] > 0 else "NOT SHOWN"}
    if extra:
        summary["quotes"] = {k: sum(e[k] for e in extra.values()) / len(extra) for k in ("quote_lines", "matched", "quote_share")}
        print("Quotes: " + json.dumps(summary["quotes"]))
    print(f"Primary: C-{code}@{DR.PRIMARY:g} − C-draft@{DR.PRIMARY:g}: {p[0]:+.4f} [{p[1]:+.4f}, {p[2]:+.4f}] {summary['H_primary']['verdict']}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
