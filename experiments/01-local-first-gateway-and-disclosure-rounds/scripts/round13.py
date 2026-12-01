"""Round 13: confirmation of the redacted cascade with a de-identified whole-record fallback on 400 new Synthetic
Hospital chief-complaint questions (sh_items.complaints). docs/prereg_draft_retrieval.md, "Round 13".

Per item, local 2B: draft, whole-record answer (letter probabilities), closed-book answer (no record, control).
Cloud 9B: C-whole (original whole record, reference), C-whole-red (de-identified whole record), C-gate-red (the 5% cut
searched with question + local draft, redacted). Redaction is round12.redactor (Synthetic Hospital has no patient
names or birth dates: provider names and per-patient date shift). Policy, scored offline (scripts/round13_eval.py):
local if confidence >= 0.95 or local == C-gate-red, else C-whole-red.
SHARD="k/n" makes a process handle items[k::n] end to end; a later pass without SHARD merges the files.
"""
import json

import draft_retrieval as DR  # first: it puts the ported LongHealth modules on sys.path
import lh_common as L
import round8 as R8
import round12 as R12

CLOSED = "(No patient documents are available. Answer from the question and options alone.)"


def run(items, out, Engine):
    shard = DR.os.environ.get("SHARD")
    if not shard:
        for name in ("local", "cloud"):
            done = {}
            for f in sorted(out.glob(f"{name}-shard*.jsonl")):
                done |= {r["key"]: r for r in map(json.loads, f.read_text().splitlines())}
            (out / f"{name}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in done.values()))
            print(f"round 13: merged {len(done)} {name} answers", flush=True)
        return
    k, n = map(int, shard.split("/"))
    items = items[k::n]
    local = Engine(DR.LOCAL, DR.os.environ.get("DTYPE_LOCAL", "float16")); print(json.dumps(local.identity), flush=True)
    path = out / f"local-shard{k}.jsonl"
    jobs = [(f"{it['id']}|draft", [{"role": "system", "content": DR.DRAFT_SYSTEM}, {"role": "user", "content":
             f"Patient documents:\n{it['documents']}\n\nQuestion: {it['question']}"}], DR.DRAFT_TOKENS) for it in items]
    jobs += [(f"{it['id']}|L-whole", L.qa_messages(it["documents"], it), DR.ANSWER_TOKENS) for it in items]
    jobs += [(f"{it['id']}|L-closed", L.qa_messages(CLOSED, it), DR.ANSWER_TOKENS) for it in items]
    drafts = DR.generate(local, jobs, path, "local")
    del local; DR.free()
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    jobs = []
    for it in items:
        red = R12.redactor(it, None)
        rit = R12.redacted_item(it, red)
        gate = R8.cuts(it, it["question"] + "\n" + drafts[f"{it['id']}|draft"]["text"], (0.05,))[0.05]
        jobs += [(f"{it['id']}|C-whole", L.qa_messages(it["documents"], it), DR.ANSWER_TOKENS),
                 (f"{it['id']}|C-whole-red", L.qa_messages(red(it["documents"]), rit), DR.ANSWER_TOKENS),
                 (f"{it['id']}|C-gate-red", L.qa_messages(red(gate), rit), DR.ANSWER_TOKENS)]
    DR.generate(cloud, jobs, out / f"cloud-shard{k}.jsonl", "cloud")
    print("round 13 shard done", flush=True)
