"""Round 8: contrast escalation (docs/prereg_draft_retrieval.md, "Round 8").

For questions the confidence 0.95 + agreement policy escalates (local not confident and local ≠ cloud on the 5% cut),
the cloud answers bounded cuts instead of the whole record:
  C-con@s   context-preserving cut searched with the question plus the text of the two disputed options
  C-ctxd@s  the same cut searched with the question plus the local draft (same-size comparison; 20% only)
on LongHealth (round-3 drafts, round-5 confidences) and the fresh Synthetic Hospital set (round 6).
"""
import json, re
from pathlib import Path

import lh_common as L
import draft_retrieval as DR
import round2 as R2
import cascade_conf as CC

R = R2.MAIN.parent
TAU = 0.95


def option_text(item, letter):
    return dict(re.findall(r"^([A-F]): (.*)$", item["options"], re.M)).get(letter, "")


def escalated(items, local, gate_cloud, whole, drafts, conf, name):
    rows = CC.rows_for(name, items, local, gate_cloud, whole, drafts, conf)
    return [(it, r) for it, r in zip(items, rows) if r["conf"] < TAU and r["L"] != r["gate"]]


def cuts(it, query, shares):
    sents, order, _ = R2.bm25_order(it["documents"], query)
    units = R2.context_units(it["documents"], sents)
    return {s: R2.structured(it["documents"], sents, R2.fill(sents, order, s, units)) for s in shares}


def run(lh, sh, out, Engine):
    rd = CC.rd
    sets = [(lh, rd(R / "round3/local-whole.jsonl"), rd(R / "round3/cloud.jsonl"), rd(R / "main/cloud.jsonl"),
             rd(R / "round3/drafts.jsonl"), rd(R / "round5/conf.jsonl"), "LH"),
            (sh, rd(R / "round6/local-whole.jsonl"), rd(R / "round6/cloud.jsonl"), rd(R / "round6/cloud.jsonl"),
             rd(R / "round6/drafts.jsonl"), rd(R / "round6/local-whole.jsonl"), "SH6")]
    jobs = []
    for items, loc, cl, wh, dr, conf, name in sets:
        esc = escalated(items, loc, cl, wh, dr, conf, name)
        print(f"{name}: {len(esc)} escalated questions", flush=True)
        for it, r in esc:
            con = it["question"] + "\n" + option_text(it, r["L"]) + "\n" + option_text(it, r["gate"])
            for code, q, shares in (("con", con, (0.1, 0.2)), ("ctxd", it["question"] + "\n" + dr[it["id"]]["text"], (0.2,))):
                for s, text in cuts(it, q, shares).items():
                    jobs.append((f"{it['id']}|C-{code}@{s:g}", L.qa_messages(text, it), DR.ANSWER_TOKENS))
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    DR.generate(cloud, jobs, out / "cloud.jsonl", "cloud")
    print("round 8 generations done; evaluate with scripts/round8_eval.py", flush=True)
