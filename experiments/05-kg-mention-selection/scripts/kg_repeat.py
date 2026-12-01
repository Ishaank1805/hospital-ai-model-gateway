"""Descriptive same-stack repeatability check; never selects or changes a method."""
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kg_eval import C, PINS, read, identity, write_new
from kg_selector.runtime import Generator

run = Path(sys.argv[1])
chosen = json.loads((run / "frozen.json").read_text())["method"]
contexts = read(run / "contexts-test.jsonl")
full = [r for r in contexts if r["method"] == "full_note"]
patients = []
for qtype in sorted({r["qtype"] for r in full}):
    patients.extend(sorted([r for r in full if r["qtype"] == qtype],
                           key=lambda r: hashlib.sha256(r["patient_id"].encode()).hexdigest())[:8])
assert len(patients) == 32
ids = {r["patient_id"] for r in patients}
jobs = [r for r in contexts if r["patient_id"] in ids and r["method"] in ("full_note", chosen)]
assert len(jobs) == 64
old = {(r["patient_id"], r["method"]): r["answer"] for p in run.glob("answers-test-*-of-*.jsonl") for r in read(p)}
g = Generator(PINS["reader"]["model"], PINS["reader"]["revision"])
identity(run, "repeatability", identity=g.identity, n=64, batch_size=8, batch_composition_different=True)
messages = [[{"role": "system", "content": C.SYSTEM_PROMPT},
             {"role": "user", "content": C.build_prompt(r["context"] or C.EMPTY_PLACEHOLDER, r["question"])}] for r in jobs]
answers = g.generate(messages, max_new_tokens=100, batch_size=8)
rows = [{"patient_id": r["patient_id"], "method": r["method"], "old": old[(r["patient_id"], r["method"])], "new": answer,
         "exact": answer == old[(r["patient_id"], r["method"])],
         "between_output_f1": C.squad_f1(answer, old[(r["patient_id"], r["method"])])} for r, answer in zip(jobs, answers)]
result = {"n": len(rows), "exact_match_rate": sum(r["exact"] for r in rows) / len(rows),
          "mean_between_output_f1": sum(r["between_output_f1"] for r in rows) / len(rows),
          "scope": "32 test patients, 8 per type, full and frozen KG; different batch composition; no retuning", "rows": rows}
write_new(run / "repeatability.json", result)
print(json.dumps({k: v for k, v in result.items() if k != "rows"}, indent=2), flush=True)
