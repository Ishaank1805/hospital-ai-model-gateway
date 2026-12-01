"""Actual-model numerical/JSON smoke check before any downstream evaluation."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kg_selector.runtime import Generator, ROOT, extract_queries

pins = json.loads((ROOT / "kg_selector/models.json").read_text())
key = sys.argv[1] if len(sys.argv) > 1 else "qwen25"
model = Generator(pins[key]["model"], pins[key]["revision"])
print(json.dumps(model.identity), flush=True)
queries = ["Show my medications", "Why was metformin stopped?", "Was pneumonia ruled out?"]
if key == "reader":
    from kg_selector.runtime import load_source
    c = load_source("ported/ishaan_12c11da/scripts/selqa_common.py", "reader_smoke_prompt")
    context = "The patient takes metformin 500 mg twice daily."
    questions = ["Which medication does the patient take?", "What is the metformin dose per administration?"]
    answers = model.generate([[{"role": "system", "content": c.SYSTEM_PROMPT},
                               {"role": "user", "content": c.build_prompt(context, question)}]
                              for question in questions], max_new_tokens=100, batch_size=1)
    print(json.dumps(list(zip(questions, answers)), indent=2), flush=True)
    assert "metformin" in answers[0].lower(), "reader failed explicit medication retrieval"
    assert all(answer.strip() and set(answer.strip()) != {"!"} for answer in answers)
    # Dose correctness is reported separately, not treated as a runtime guarantee.
    print("dose_fact_correct=", "500" in answers[1], flush=True)
    model.close()
    print("ACTUAL READER SMOKE PASSED", flush=True)
    sys.exit(0)
results = extract_queries(model, queries, batch_size=1)
print(json.dumps(list(zip(queries, results)), indent=2), flush=True)
assert not any(r["parse_error"] for r in results), "JSON extraction failed"
assert "medicine" in results[0]["categories"]
assert any("metformin" in t.lower() for t in results[1]["terms"])
assert any("pneumonia" in t.lower() for t in results[2]["terms"])
model.close()
print("ACTUAL MODEL SMOKE PASSED", flush=True)
