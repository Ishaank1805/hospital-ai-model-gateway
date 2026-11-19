import sys; from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT/"ported/ishaan_7077e6e")); sys.path.insert(0, str(ROOT/"scripts"))
import lh_common as L, draft_retrieval as DR, round2 as R
it = L.build_items(L.load_benchmark(DR.DATA), tasks=("T1",))[3]
sents, order, toks = R.bm25_order(it["documents"], it["question"])
picks = [j for j in (10, 57, 120) if len(toks[j]) >= 6]
lines = []
for k, j in enumerate(picks):
    w = sents[j][2].split(); lines.append(f"{k+1}. " + " ".join(w[:3] + w[4:]).replace(",", ""))  # drop a word, strip commas
lines += ["The patient seems fine.", "- " + sents[picks[0]][2]]  # an invented line and a duplicate
got = R.match_quotes("\n".join(lines), toks)
print("picked", picks, "matched", got); assert got == picks, got
