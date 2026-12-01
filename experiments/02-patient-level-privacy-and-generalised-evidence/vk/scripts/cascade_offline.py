"""Exploratory (post hoc) agreement cascades from the main study's committed answers. CPU only.

Policy "agree@cut -> X": the local model answers from the whole record; the cloud answers from a cut. If their
letters agree, that answer is final; otherwise the fallback X answers (cloud whole record, or a bigger cut).
Disclosure = cut share for everyone + fallback share for the disagreeing questions. No parameters are fitted.
Writes reports/draft-retrieval/cascade-offline.json.
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
sys.path.insert(0, str(ROOT / "scripts"))
import lh_common as L  # noqa: E402
import draft_retrieval as DR  # noqa: E402

R = ROOT / "reports/draft-retrieval/main"
items = L.build_items(L.load_benchmark(DR.DATA), tasks=("T1",))
read = lambda f: {json.loads(l)["key"]: json.loads(l) for l in open(R / f)}
local, cloud, drafts = read("local-whole.jsonl"), read("cloud.jsonl"), read("drafts.jsonl")


def cut_share(it, code):
    if code == "C-whole":
        return 1.0
    kind, s = code[2:].split("@")
    q = {"q": it["question"], "draft": it["question"] + "\n" + drafts[it["id"]]["text"], "opts": it["question"] + "\n" + it["options"]}[kind]
    return L.disclosure(it["documents"], L.bm25_cut(it["documents"], q, float(s)))[0]


share = {}
rows = []
for it in items:
    gold = DR.letter_of(it)
    ans = {"L": L.choice(local[it["id"]]["text"])}
    for c in ["C-whole"] + [f"C-{k}@{s:g}" for s in DR.SHARES for k in ("q", "draft", "opts")]:
        ans[c] = L.choice(cloud[f"{it['id']}|{c}"]["text"])
        share[(it["id"], c)] = cut_share(it, c)
    rows.append((it, gold, ans))

out = {}
for gate in [f"C-{k}@{s:g}" for s in DR.SHARES for k in ("q", "draft", "opts")]:
    for fb in ["C-whole", "C-draft@0.2", "L"]:
        acc = sent = esc = 0
        per = []
        for it, gold, a in rows:
            agree = a["L"] == a[gate]
            final = a["L"] if agree else a[fb]
            w = share[(it["id"], gate)] + (0 if agree or fb == "L" else share[(it["id"], fb)])
            acc += final == gold; sent += w; esc += not agree
            per.append({"patient_id": it["patient_id"], "loss": float(final == gold)})
        ci = DR.mean_ci(per)
        out[f"{gate} -> {fb}"] = {"accuracy": acc / len(rows), "ci": ci[1:], "words_sent": sent / len(rows), "disagree": esc / len(rows)}
(ROOT / "reports/draft-retrieval/cascade-offline.json").write_text(json.dumps(out, indent=1))
print("| Gate cut | Fallback | Accuracy [95% CI] | Words sent | Disagree |\n|---|---|---|---:|---:|")
for k, v in out.items():
    g, f = k.split(" -> ")
    print(f"| {g} | {f} | {v['accuracy']:.3f} [{v['ci'][0]:.3f}, {v['ci'][1]:.3f}] | {v['words_sent']:.3f} | {v['disagree']:.3f} |")
