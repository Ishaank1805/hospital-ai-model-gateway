"""The full disclosure pipeline on a fresh item set (rounds 10 and 11).

Per item: the local 2B writes a draft and answers from the whole record (with letter probabilities); the cloud 9B
answers the 5% draft cut (C-ctxd@0.05) and the whole record (C-whole, reference). For items the confidence 0.95 +
agreement policy escalates (local confidence < 0.95 and local ≠ cloud on the 5% cut), the cloud also answers bounded
cuts: contrast (question + both disputed options) at 10% and 20%, and the draft cut at 20%. Keys match earlier
rounds, so cascade_conf / per_patient / round8_eval read the outputs directly.
"""
import json

import lh_common as L
import draft_retrieval as DR
import round8 as R8

TAU = 0.95


def conf_of(rec):
    lp, ch = rec.get("letter_probs") or {}, L.choice(rec["text"])
    z = sum(v for k, v in lp.items() if k in "ABCDE") or 1.0
    return lp.get(ch, 0.0) / z if ch else 0.0


def run(items, out, Engine):
    out.mkdir(parents=True, exist_ok=True)
    local = Engine(DR.LOCAL, "float16"); print(json.dumps(local.identity), flush=True)
    drafts = DR.generate(local, [(it["id"], [{"role": "system", "content": DR.DRAFT_SYSTEM}, {"role": "user", "content":
                                  f"Patient documents:\n{it['documents']}\n\nQuestion: {it['question']}"}], DR.DRAFT_TOKENS) for it in items],
                         out / "drafts.jsonl", "local/draft")
    lwhole = DR.generate(local, [(it["id"], L.qa_messages(it["documents"], it), DR.ANSWER_TOKENS) for it in items],
                         out / "local-whole.jsonl", "local/whole")
    del local; DR.free()
    cloud = Engine(DR.CLOUD, "float16"); print(json.dumps(cloud.identity), flush=True)
    query = {it["id"]: it["question"] + "\n" + drafts[it["id"]]["text"] for it in items}
    jobs = [(f"{it['id']}|C-ctxd@0.05", L.qa_messages(R8.cuts(it, query[it["id"]], (0.05,))[0.05], it), DR.ANSWER_TOKENS) for it in items]
    jobs += [(f"{it['id']}|C-whole", L.qa_messages(it["documents"], it), DR.ANSWER_TOKENS) for it in items]
    ans = DR.generate(cloud, jobs, out / "cloud.jsonl", "cloud/gate+whole")
    extra = []
    for it in items:
        l, g = L.choice(lwhole[it["id"]]["text"]), L.choice(ans[f"{it['id']}|C-ctxd@0.05"]["text"])
        if conf_of(lwhole[it["id"]]) < TAU and l != g:
            con = it["question"] + "\n" + R8.option_text(it, l) + "\n" + R8.option_text(it, g)
            for code, q, shares in (("con", con, (0.1, 0.2)), ("ctxd", query[it["id"]], (0.2,))):
                extra += [(f"{it['id']}|C-{code}@{s:g}", L.qa_messages(t, it), DR.ANSWER_TOKENS) for s, t in R8.cuts(it, q, shares).items()]
    print(f"escalated items: {len(extra) // 3}", flush=True)
    DR.generate(cloud, extra, out / "cloud.jsonl", "cloud/escalated")
    del cloud; DR.free()
