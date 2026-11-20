"""Round 19 (fourth review E3; docs/prereg_draft_retrieval.md, "Round 19"): an LLM minimiser.

Inside the hospital the local 2B rewrites each redacted payload, given the question and options, keeping only what the
question needs (REWRITE prompt). For every question the local model is not confident on (round-10 Synthetic Hospital
set and round 13): the 2B rewrites the redacted 5% cut and the redacted whole record (keys `{id}|M-gate`,
`{id}|M-whole`); the cloud 9B answers each rewrite (`{id}|C-gate-llm`, `{id}|C-whole-llm`). Policy: local if
confident or local == C-gate-llm, else C-whole-llm. Attack: the 9B on what that policy sent (questions + options +
rewritten cut + rewritten whole record if escalated), ten registry entries with the round-17 sa decoys
(`{set}:{pid}|L-sa-llm`). SHARD="k/n" handles patients with index % n == k; a pass without SHARD merges.
"""
import json
from collections import defaultdict

import draft_retrieval as DR  # first: it puts the ported LongHealth modules on sys.path
import lh_common as L
import round12 as R12
import round14 as R14
import round15 as R15
import round16 as R16
import round17 as R17

TAU = 0.95
REWRITE = ("You are a privacy filter inside a hospital. Rewrite the clinical text so that it keeps only the facts needed "
           "to answer the question. Remove every diagnosis, medication, procedure, history item, demographic detail and date "
           "that the question does not need. Do not answer the question and do not add anything. Output only the rewritten text.")
TOKENS = {"gate": 200, "whole": 400}


def rewrite_messages(rit, text):
    return [{"role": "system", "content": REWRITE},
            {"role": "user", "content": f"Question: {rit['question']}\nOptions:\n{rit['options']}\n\nClinical text:\n{text}"}]


def sent_texts(rows, ans):
    """Per patient: what the minimised policy sent (redacted questions + options and the rewrites)."""
    out = defaultdict(str)
    for r in rows:
        i = r["item"]["id"]
        if r["conf"] >= TAU or f"{i}|M-gate" not in ans:
            continue
        red = R12.redactor(r["item"], None)
        out[r["pid"]] += "\n" + red(r["item"]["question"] + "\n" + r["item"]["options"]) + "\n" + ans[f"{i}|M-gate"]["text"]
        if r["L"] != L.choice(ans[f"{i}|C-gate-llm"]["text"]):
            out[r["pid"]] += "\n" + ans[f"{i}|M-whole"]["text"]
    return out


def run(db, out, Engine):
    shard = DR.os.environ.get("SHARD")
    if not shard:
        for kind in ("local", "cloud"):
            done = {}
            for f in sorted(out.glob(f"{kind}-shard*.jsonl")):
                done |= {r["key"]: r for r in map(json.loads, f.read_text().splitlines())}
            (out / f"{kind}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in done.values()))
            print(f"round 19: merged {len(done)} {kind} answers", flush=True)
        return
    k, n = map(int, shard.split("/"))
    prof = R15.profiles(db)
    sets = {s: rows for s, rows in R14.common_rows(db).items() if s != "LH0"}
    pids = sorted({r["pid"] for rows in sets.values() for r in rows})
    mine = {p for i, p in enumerate(pids) if i % n == k}
    todo = [r for rows in sets.values() for r in rows if r["pid"] in mine and r["conf"] < TAU]
    local = Engine(DR.LOCAL, DR.os.environ.get("DTYPE_LOCAL", "float16")); print(json.dumps(local.identity), flush=True)
    jobs = []
    for r in todo:
        it = r["item"]; red = R12.redactor(it, None); rit = R12.redacted_item(it, red)
        jobs += [(f"{it['id']}|M-gate", rewrite_messages(rit, red(r["gate"])), TOKENS["gate"]),
                 (f"{it['id']}|M-whole", rewrite_messages(rit, red(it["documents"])), TOKENS["whole"])]
    rw = DR.generate(local, jobs, out / f"local-shard{k}.jsonl", "rewrites")
    del local; DR.free()
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    jobs = []
    for r in todo:
        it = r["item"]; rit = R12.redacted_item(it, R12.redactor(it, None))
        jobs += [(f"{it['id']}|C-{c}-llm", L.qa_messages(rw[f"{it['id']}|M-{c}"]["text"], rit), DR.ANSWER_TOKENS) for c in ("gate", "whole")]
    path = out / f"cloud-shard{k}.jsonl"
    ans = DR.generate(cloud, jobs, path, "answers")
    jobs = []
    for name, rows in sets.items():
        texts = sent_texts([r for r in rows if r["pid"] in mine], rw | ans)
        nm = defaultdict(set)
        for r in rows:
            nm[r["pid"]] |= R16.named(r["pid"], r["item"]["question"] + "\n" + r["item"]["options"], prof)
        jobs += [(f"{name}:{pid}|L-sa-llm", R15.attack_messages(t, R17.sa_candidates(pid, nm[pid], prof, 10), prof), 8)
                 for pid, t in sorted(texts.items()) if t.strip()]
    DR.generate(cloud, jobs, path, "attack")
    print("round 19 shard done", flush=True)
