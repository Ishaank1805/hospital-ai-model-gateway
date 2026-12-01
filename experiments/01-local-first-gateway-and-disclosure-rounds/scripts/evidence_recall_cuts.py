"""How much gold evidence a BM25 cut keeps, for each way of building the query (clarifications.md items 7, 43).

CPU only. Uses Ishaan's BM25 sentence cut and evidence-recall measure unchanged, on LongHealth task 1.
Query types:
  question            the clinician's question alone (what a deployed gateway has)
  question+options    question and all five options (Ishaan's P2 / frontier cut)
  question+correct    question and the correct option only (a perfect local draft)
  question+wrong      question and the four wrong options (a draft that names only wrong answers)
Writes reports/rescoring/evidence-recall-cuts.json and prints a markdown table.
"""
import json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ported" / "ishaan_7077e6e"))
import lh_common as L  # noqa: E402

SHARES = [0.02, 0.05, 0.1, 0.2, 0.3]
items = [it for it in L.build_items(L.load_benchmark(ROOT / "data/external/longhealth/benchmark_v5.json"), tasks=("T1",))
         if L.evidence_recall(it["evidence"], it["documents"]) is not None]  # evidence with clinical words


def queries(it):
    opts = re.findall(r"^[A-F]: (.*)$", it["options"], re.M)
    return {"question": it["question"], "question+options": it["question"] + "\n" + it["options"],
            "question+correct": it["question"] + "\n" + it["correct"],
            "question+wrong": it["question"] + "\n" + "\n".join(o for o in opts if o != it["correct"])}


res = {}
for name in queries(items[0]):
    for share in SHARES:
        rec, full, sent = [], 0, []
        for it in items:
            cut = L.bm25_cut(it["documents"], queries(it)[name], share)
            r = L.evidence_recall(it["evidence"], cut)
            rec.append(r); full += r >= 0.999
            sent.append(L.disclosure(it["documents"], cut)[0])
        res[f"{name}@{share:g}"] = {"query": name, "share": share, "n": len(items), "mean_evidence_recall": sum(rec) / len(rec),
                                     "all_evidence_kept": full / len(items), "mean_words_sent": sum(sent) / len(sent)}

dest = ROOT / "reports/rescoring/evidence-recall-cuts.json"
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(res, indent=1))
print(f"LongHealth task 1, {len(items)} questions with evidence annotations. Cell: mean evidence recall / share with all evidence kept.\n")
print("| Query | " + " | ".join(f"{s:.0%} cut" for s in SHARES) + " |\n|---|" + "---:|" * len(SHARES))
for name in queries(items[0]):
    print(f"| {name} | " + " | ".join(f"{res[f'{name}@{s:g}']['mean_evidence_recall']:.3f} / {res[f'{name}@{s:g}']['all_evidence_kept']:.2f}" for s in SHARES) + " |")
print("\nMean share of words actually sent: " + ", ".join(f"{s:.0%} → {res[f'question@{s:g}']['mean_words_sent']:.3f}" for s in SHARES))
