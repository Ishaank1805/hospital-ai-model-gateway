"""Round 20 (fourth review E3, second attempt; docs/prereg_draft_retrieval.md, "Round 20"): an extractive LLM minimiser.

Round 19's 2B rewriter mostly answered the question instead of rewriting (451 of 556 rewrites were 15 words or
fewer). Here the 2B only selects: it sees the redacted text as numbered sentences and lists the numbers of those the
question needs (at most 8 from the 5% cut, 15 from the whole record); the selected sentences are sent verbatim, in
order. Unparseable or empty selections send nothing (counted). Keys: `{id}|X-gate`, `{id}|X-whole` (2B selections),
`{id}|C-gate-ext`, `{id}|C-whole-ext` (9B answers), `{set}:{pid}|X-sa-ext` (9B attack, round-17 sa decoys).
Policy: local if confident or local == C-gate-ext, else C-whole-ext. Same sets as rounds 17-19.
SHARD="k/n" handles patients with index % n == k; a pass without SHARD merges.
"""
import json, re
from collections import defaultdict

import draft_retrieval as DR  # first: it puts the ported LongHealth modules on sys.path
import lh_common as L
import round12 as R12
import round14 as R14
import round15 as R15
import round16 as R16
import round17 as R17

TAU = 0.95
LIMIT = {"gate": 8, "whole": 15}
SELECT = ("You are a privacy filter inside a hospital. Below are numbered sentences from a patient's record. List the "
          "numbers of the sentences that are needed to answer the question, at most {k}, as comma-separated numbers. "
          "Choose as few as possible. Do not answer the question and do not write anything else.")


def numbered(text):
    return [t.strip() for _, _, t in L.C.split_sentences(text) if t.strip()]


def select_messages(rit, sents, k):
    body = "\n".join(f"{i}. {s}" for i, s in enumerate(sents, 1))
    return [{"role": "system", "content": SELECT.format(k=k)},
            {"role": "user", "content": f"Question: {rit['question']}\nOptions:\n{rit['options']}\n\nSentences:\n{body}"}]


def picked(sel_text, sents, k):
    nums = []
    for m in re.findall(r"\d+", sel_text):
        i = int(m)
        if 1 <= i <= len(sents) and i not in nums:
            nums.append(i)
    return "\n".join(sents[i - 1] for i in sorted(nums[:k]))


def texts_for(r, ans):
    """(redacted item, {gate, whole}: text sent) for one non-confident row; ans holds the 2B selections."""
    it = r["item"]; red = R12.redactor(it, None)
    src = {"gate": red(r["gate"]), "whole": red(it["documents"])}
    return R12.redacted_item(it, red), {c: picked(ans[f"{it['id']}|X-{c}"]["text"], numbered(src[c]), LIMIT[c]) for c in src}


def sent_texts(rows, ans):
    out = defaultdict(str)
    for r in rows:
        i = r["item"]["id"]
        if r["conf"] >= TAU or f"{i}|X-gate" not in ans:
            continue
        rit, t = texts_for(r, ans)
        out[r["pid"]] += "\n" + rit["question"] + "\n" + rit["options"] + "\n" + t["gate"]
        if r["L"] != L.choice(ans[f"{i}|C-gate-ext"]["text"]):
            out[r["pid"]] += "\n" + t["whole"]
    return out


def run(db, out, Engine):
    shard = DR.os.environ.get("SHARD")
    if not shard:
        for kind in ("local", "cloud"):
            done = {}
            for f in sorted(out.glob(f"{kind}-shard*.jsonl")):
                done |= {r["key"]: r for r in map(json.loads, f.read_text().splitlines())}
            (out / f"{kind}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in done.values()))
            print(f"round 20: merged {len(done)} {kind} answers", flush=True)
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
        jobs += [(f"{it['id']}|X-gate", select_messages(rit, numbered(red(r["gate"])), LIMIT["gate"]), 40),
                 (f"{it['id']}|X-whole", select_messages(rit, numbered(red(it["documents"])), LIMIT["whole"]), 60)]
    sel = DR.generate(local, jobs, out / f"local-shard{k}.jsonl", "selections")
    del local; DR.free()
    cloud = Engine(DR.CLOUD, DR.os.environ.get("DTYPE_CLOUD", "float16")); print(json.dumps(cloud.identity), flush=True)
    jobs = []
    for r in todo:
        rit, t = texts_for(r, sel)
        jobs += [(f"{r['item']['id']}|C-{c}-ext", L.qa_messages(t[c] or "(no excerpt)", rit), DR.ANSWER_TOKENS) for c in ("gate", "whole")]
    path = out / f"cloud-shard{k}.jsonl"
    ans = DR.generate(cloud, jobs, path, "answers")
    jobs = []
    for name, rows in sets.items():
        texts = sent_texts([r for r in rows if r["pid"] in mine], sel | ans)
        nm = defaultdict(set)
        for r in rows:
            nm[r["pid"]] |= R16.named(r["pid"], r["item"]["question"] + "\n" + r["item"]["options"], prof)
        jobs += [(f"{name}:{pid}|X-sa-ext", R15.attack_messages(t, R17.sa_candidates(pid, nm[pid], prof, 10), prof), 8)
                 for pid, t in sorted(texts.items()) if t.strip()]
    DR.generate(cloud, jobs, path, "attack")
    print("round 20 shard done", flush=True)


if __name__ == "__main__":  # self-check of the selection parser
    s = ["A.", "B.", "C."]
    assert picked("2, 3, 9, 2", s, 8) == "B.\nC." and picked("none", s, 8) == "" and picked("3,1", s, 1) == "C."
    print("ok")
