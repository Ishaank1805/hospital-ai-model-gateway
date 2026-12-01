"""Round 3: a weaker local model (Qwen3.5-2B) with the context-preserving cut, and a prospective agreement cascade
(docs/prereg_draft_retrieval.md, "Round 3"). The cloud's whole-record answers are the main study's, reused
(same model, prompt, items and decoding)."""
import json
from pathlib import Path

import lh_common as L
import draft_retrieval as DR
import round2 as R2

SHARES = (0.05, 0.1)
GATE = 0.05
H6_MARGIN, H6_MAX_WORDS = -0.03, 0.5


def run(items, out, Engine, whole_from_main=True, shares=SHARES):
    """whole_from_main=False: the cloud also answers the whole record (datasets other than LongHealth)."""
    read = lambda f: {json.loads(l)["key"]: json.loads(l) for l in open(R2.MAIN / f)}
    main_cloud = read("cloud.jsonl") if whole_from_main else None
    local = Engine(DR.LOCAL, "float16"); print(json.dumps(local.identity), flush=True)
    drafts = DR.generate(local, [(it["id"], [{"role": "system", "content": DR.DRAFT_SYSTEM},
                                             {"role": "user", "content": f"Patient documents:\n{it['documents']}\n\nQuestion: {it['question']}"}],
                                  DR.DRAFT_TOKENS) for it in items], out / "drafts.jsonl", "local/draft")
    lwhole = DR.generate(local, [(it["id"], L.qa_messages(it["documents"], it), DR.ANSWER_TOKENS) for it in items],
                         out / "local-whole.jsonl", "local/whole")
    del local; DR.free()

    payload = {}
    for it in items:
        for code, q in (("d", it["question"] + "\n" + drafts[it["id"]]["text"]), ("q", it["question"])):
            sents, order, _ = R2.bm25_order(it["documents"], q)
            units = R2.context_units(it["documents"], sents)
            for s in shares:
                payload[(it["id"], f"C-ctx{code}@{s:g}")] = R2.structured(it["documents"], sents, R2.fill(sents, order, s, units))
    if not whole_from_main:
        payload.update({(it["id"], "C-whole"): it["documents"] for it in items})
    cloud = Engine(DR.CLOUD, "float16"); print(json.dumps(cloud.identity), flush=True)
    byid = {it["id"]: it for it in items}
    ans = DR.generate(cloud, [(f"{i}|{c}", L.qa_messages(p, byid[i]), DR.ANSWER_TOKENS) for (i, c), p in payload.items()],
                      out / "cloud.jsonl", "cloud")
    del cloud; DR.free()

    letter = lambda t: L.choice(t)
    rows = []
    for it in items:
        g = DR.letter_of(it)
        r = {"patient_id": it["patient_id"], "gold": g, "L": letter(lwhole[it["id"]]["text"]),
             "C-whole": letter((main_cloud or ans)[f"{it['id']}|C-whole"]["text"])}
        for c in [f"C-ctx{k}@{s:g}" for k in "dq" for s in shares]:
            r[c] = letter(ans[f"{it['id']}|{c}"]["text"])
            r[c + "/sent"] = L.disclosure(it["documents"], payload[(it["id"], c)])[0]
            r[c + "/ev"] = L.evidence_recall(it["evidence"], payload[(it["id"], c)])
        for s in shares:
            gate = f"C-ctxd@{s:g}"
            agree = r["L"] == r[gate]
            r[f"cascade@{s:g}"] = r["L"] if agree else r["C-whole"]
            r[f"cascade@{s:g}/sent"] = r[gate + "/sent"] + (0.0 if agree else 1.0)
        rows.append(r)

    acc = lambda c: [{"patient_id": r["patient_id"], "loss": float(r[c] == r["gold"])} for r in rows]
    diff = lambda a, b: DR.mean_ci([{"patient_id": r["patient_id"], "loss": float(r[a] == r["gold"]) - float(r[b] == r["gold"])} for r in rows])
    summary = {"n": len(rows), "conditions": {}}
    print("\n| Condition | Letter acc [95% CI] | Words sent | Evidence recall |\n|---|---|---:|---:|")
    for c in ["L", "C-whole"] + [f"C-ctx{k}@{s:g}" for k in "dq" for s in shares] + [f"cascade@{s:g}" for s in shares]:
        ci = DR.mean_ci(acc(c))
        sent = sum(r.get(c + "/sent", 0.0 if c == "L" else 1.0) for r in rows) / len(rows)
        ev = [r[c + "/ev"] for r in rows if r.get(c + "/ev") is not None]
        summary["conditions"][c] = {"letter": ci[0], "ci": ci[1:], "words_sent": sent, "evidence": sum(ev) / len(ev) if ev else None}
        print(f"| {c} | {ci[0]:.3f} [{ci[1]:.3f}, {ci[2]:.3f}] | {sent:.3f} | {summary['conditions'][c]['evidence'] or 0:.3f} |")
    h5, h7 = diff("C-ctxd@0.1", "L"), diff("C-ctxd@0.1", "C-ctxq@0.1")
    h6 = diff(f"cascade@{GATE:g}", "C-whole"); h6w = summary["conditions"][f"cascade@{GATE:g}"]["words_sent"]
    summary["H5_ctxd10_minus_local"] = {"diff_ci": h5, "verdict": "BETTER" if h5[1] > 0 else "NOT SHOWN"}
    summary["H6_cascade_minus_whole"] = {"diff_ci": h6, "words_sent": h6w,
                                         "verdict": "NON-INFERIOR" if h6[1] > H6_MARGIN and h6w <= H6_MAX_WORDS else "NOT SHOWN"}
    summary["H7_ctxd10_minus_ctxq10"] = {"diff_ci": h7, "verdict": "BETTER" if h7[1] > 0 else "NOT SHOWN"}
    summary["disagree@gate"] = sum(r["L"] != r[f"C-ctxd@{GATE:g}"] for r in rows) / len(rows)
    for k in ("H5_ctxd10_minus_local", "H6_cascade_minus_whole", "H7_ctxd10_minus_ctxq10"):
        d = summary[k]["diff_ci"]; print(f"{k}: {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] {summary[k]['verdict']}")
    print(f"cascade@{GATE:g} words sent {h6w:.3f}, disagreement {summary['disagree@gate']:.3f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
