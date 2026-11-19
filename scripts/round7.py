"""Round 7: date-shifted disclosure (docs/prereg_draft_retrieval.md, "Round 7").

For LongHealth (round-3 drafts) and Synthetic Hospital (round-4 drafts) the cloud answers the 5% gate cut and the
whole record, each with and without per-patient date shifting (scripts/dateshift.py), on the same GPU. The local
answers and confidences are the committed round-5 ones; scoring is offline (scripts/round7_eval.py).
"""
import json
from pathlib import Path

import lh_common as L
import draft_retrieval as DR
import round2 as R2
import dateshift as DS

R = R2.MAIN.parent


def payloads(items, drafts):
    out = {}
    for it in items:
        sents, order, _ = R2.bm25_order(it["documents"], it["question"] + "\n" + drafts[it["id"]]["text"])
        gate = R2.structured(it["documents"], sents, R2.fill(sents, order, 0.05, R2.context_units(it["documents"], sents)))
        for code, text in (("gate", gate), ("whole", it["documents"])):
            out[(it["id"], code)] = (it, text)
            p, q, o = DS.shift_item(it, text)
            out[(it["id"], code + "-ds")] = ({**it, "question": q, "options": o}, p)
    return out


def run(lh, sh, out, Engine):
    read = lambda f: {json.loads(l)["key"]: json.loads(l) for l in open(f)}
    pay = payloads(lh, read(R / "round3/drafts.jsonl")) | payloads(sh, read(R / "round4/drafts.jsonl"))
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    DR.generate(cloud, [(f"{i}|{c}", L.qa_messages(text, it), DR.ANSWER_TOKENS) for (i, c), (it, text) in pay.items()],
                out / "cloud.jsonl", "cloud")
    print("round 7 generations done; evaluate with scripts/round7_eval.py", flush=True)
