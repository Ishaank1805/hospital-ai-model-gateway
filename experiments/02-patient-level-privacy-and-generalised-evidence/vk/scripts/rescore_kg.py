"""Rescore the KG confirmation answers with content-focused measures (clarifications.md items 1, 3, 4).

Reads the committed confirmation files from git. For each method: SQuAD F1 (as reported), question-masked F1
(question words and a short stop list removed from answer and gold), gold-novel-word coverage of the context
(no reader), and paired deltas vs the full note with the original stratified bootstrap (2,000, seed 20261110).
Also the copied-question baseline. The masked score is a post hoc sensitivity check, not a pre-registered endpoint.
Writes reports/rescoring/kg-content-scores.json.
"""
import collections, json, random, re, statistics as st, string, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF, RUN = "origin/vikesh/exp/kg-emr-selection", "reports/kg/20261110-mention-v3"
STOP = set("is was were be been of and or to in on for with by at from as that this which what how did does do patient patients s his her their its it".split())
PUNCT = set(string.punctuation)


def git_jsonl(path):
    text = subprocess.run(["git", "show", f"{REF}:{RUN}/{path}"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [json.loads(l) for l in text.splitlines()]


def norm(t):
    return re.sub(r"\b(a|an|the)\b", " ", "".join(c for c in t.lower() if c not in PUNCT)).split()


def f1(p, g):
    s = sum((collections.Counter(p) & collections.Counter(g)).values())
    return 2 * s / (len(p) + len(g)) if s else float(not p and not g)


def strip_q(words, q):
    drop = set(norm(q)) | STOP
    return [w for w in words if w not in drop]


ctx = {(r["patient_id"], r["method"]): r for r in git_jsonl("contexts-confirmation.jsonl")}
ans = {(r["patient_id"], r["method"]): r for r in git_jsonl("answers-confirmation.jsonl")}
pids, methods = sorted({k[0] for k in ans}), sorted({k[1] for k in ans})
full = {p: ctx[(p, "full_note")] for p in pids}
strata = {p: full[p]["band"] + full[p]["qtype"] for p in pids}


def boot(d):
    rng, by = random.Random(20261110), collections.defaultdict(list)
    for p, x in d.items():
        by[strata[p]].append(x)
    ms = sorted(sum(v[rng.randrange(len(v))] for v in by.values() for _ in v) / len(d) for _ in range(2000))
    return [st.mean(d.values()), ms[50], ms[1949]]


score = {}
for (p, m), a in ans.items():
    q, g = full[p]["question"], full[p]["gold"]
    G = set(strip_q(norm(g), q))
    score[(p, m)] = {"squad": a["metrics"]["squad_f1"], "masked": f1(strip_q(norm(a["answer"]), q), strip_q(norm(g), q)),
                     "coverage": len(G & set(norm(ctx[(p, m)]["context"]))) / len(G) if G else 1.0}
out = {"source_ref": subprocess.run(["git", "rev-parse", REF], cwd=ROOT, capture_output=True, text=True).stdout.strip(),
       "copied_question_squad_f1": {"all": st.mean(f1(norm(full[p]["question"]), norm(full[p]["gold"])) for p in pids)},
       "methods": {}}
for qt in sorted({full[p]["qtype"] for p in pids}):
    out["copied_question_squad_f1"][qt] = st.mean(f1(norm(full[p]["question"]), norm(full[p]["gold"])) for p in pids if full[p]["qtype"] == qt)
for m in methods:
    row = {k: st.mean(score[(p, m)][k] for p in pids) for k in ("squad", "masked", "coverage")}
    if m != "full_note":
        for k in ("squad", "masked"):
            row[f"delta_{k}"] = boot({p: score[(p, m)][k] - score[(p, "full_note")][k] for p in pids})
    out["methods"][m] = row
compressed = [p for p in pids if ctx[(p, "conservative65")]["context"] != full[p]["context"]]
out["conservative65_compressed_only"] = {"n": len(compressed), "delta_squad": st.mean(score[(p, "conservative65")]["squad"] - score[(p, "full_note")]["squad"] for p in compressed)}

dest = ROOT / "reports/rescoring/kg-content-scores.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(out, indent=1))
print(f"Copied-question SQuAD F1: " + ", ".join(f"{k} {v:.3f}" for k, v in out["copied_question_squad_f1"].items()))
print("\n| Method | SQuAD F1 | Masked F1 | Context coverage | ΔSQuAD, pts [CI] | ΔMasked, pts [CI] |\n|---|---:|---:|---:|---|---|")
for m, r in out["methods"].items():
    d = lambda k: "ref" if m == "full_note" else "{:+.2f} [{:+.2f}, {:+.2f}]".format(*[100 * x for x in r[k]])
    print(f"| {m} | {r['squad']:.4f} | {r['masked']:.4f} | {r['coverage']:.3f} | {d('delta_squad')} | {d('delta_masked')} |")
c = out["conservative65_compressed_only"]
print(f"\nconservative65 on the {c['n']} notes actually cut: ΔSQuAD {100 * c['delta_squad']:+.2f} pts")
