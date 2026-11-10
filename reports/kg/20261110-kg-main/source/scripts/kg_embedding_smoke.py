"""Check which representation aligns with the supplied CUI index, without clinical QA data."""
import hashlib
import json
from pathlib import Path
import pickle
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kg_selector.runtime import ConceptIndex, ROOT

pins = json.loads((ROOT / "kg_selector/models.json").read_text())
index = ConceptIndex("artifacts", pins["sapbert"]["revision"])
with open("artifacts/sm_t047_cui_aui_eng.pkl", "rb") as f:
    names = pickle.load(f)
cuis = sorted(set(index.cuis) & set(names), key=lambda c: hashlib.sha256(str(c).encode()).hexdigest())[:100]
texts = [min((e[1] for e in names[c]), key=len) for c in cuis]
result = {"concepts": len(cuis), "rows": []}
for pooling in ("pooler", "cls"):
    got = index.search(index.encode(texts, pooling=pooling), 10)
    rows = [{"cui": c, "text": t, "neighbors": row} for c, t, row in zip(cuis, texts, got)]
    result[pooling] = {"recall_at_1": sum(c == row[0][0] for c, row in zip(cuis, got)) / len(cuis),
                       "recall_at_10": sum(c in {x[0] for x in row} for c, row in zip(cuis, got)) / len(cuis),
                       "mean_top_score": sum(row[0][1] for row in got) / len(got)}
    result["rows"].append({"pooling": pooling, "samples": rows})
with open(sys.argv[1], "x") as f:
    json.dump(result, f, indent=2)
print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2), flush=True)
