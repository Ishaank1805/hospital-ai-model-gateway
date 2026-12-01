"""Select source spans from a clinical note or legacy structured EMR on Ada."""
import argparse
import json
from pathlib import Path

from .runtime import ConceptIndex, Generator, ROOT, extract_queries, load_source
from .selection import select_spans
from .refinement import POLICIES, select_refined


def project_emr(path, with_records=False):
    source = load_source("ported/legacy_54fa835/emr.py", "legacy_emr_adapter")
    emr = source.parse_emr_file(path)
    # The legacy parser accepts string vitals; retain numeric JSON observations too.
    for record in emr.get("prescriptions", []):
        if record.get("name") in ("Systolic", "Diastolic", "Pulse") and isinstance(record.get("value"), (int, float)):
            record["value"] = str(record["value"])
    sections = source.extract_sections(emr)
    # Keep every dated observation; don't collapse repeated tests to one value.
    chunks, records = [], []
    cursor = 0
    for s in sections:
        value = f" = {s.value}" if s.value not in (None, "") else ""
        date = f" [{s.date}]" if s.date else ""
        detail_keys = ("dur", "duration", "unit", "units", "frequency", "route", "dose", "dosage",
                       "status", "medication_status", "start_date", "end_date", "stop_date", "start", "end", "stop")
        details = [f"{key}={s.raw[key]}" for key in detail_keys
                   if s.raw.get(key) not in (None, "")]
        suffix = f" ({'; '.join(details)})" if details else ""
        chunk = f"{s.category}: {s.text}{value}{date}{suffix}"
        chunks.append(chunk)
        if with_records:
            records.append({"category":s.category,"start":cursor,"end":cursor+len(chunk),
                            "raw_attributes":{key:s.raw[key] for key in (*detail_keys,"date") if s.raw.get(key) not in (None,"")}})
            cursor += len(chunk)+1
    text = "\n".join(chunks)
    return (text, records) if with_records else text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--note", type=Path)
    source.add_argument("--emr", type=Path)
    p.add_argument("--question", required=True)
    p.add_argument("--artifacts", required=True, type=Path)
    p.add_argument("--extractor", choices=["qwen25", "qwen35"], default="qwen25")
    selection = p.add_mutually_exclusive_group()
    selection.add_argument("--fraction", type=float, default=.65)
    selection.add_argument("--policy", choices=tuple(POLICIES))
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if not 0 < a.fraction <= 1:
        p.error("--fraction must be greater than zero and at most one")
    from transformers import AutoTokenizer
    pins = json.loads((ROOT / "kg_selector/models.json").read_text())
    metrics = load_source("ported/ishaan_12c11da/scripts/selqa_common.py", "span_splitter")
    note = a.note.read_text() if a.note else project_emr(a.emr)
    spans = [(s, e) for s, e, _ in metrics.split_sentences(note)]
    g = Generator(pins[a.extractor]["model"], pins[a.extractor]["revision"])
    extracted = extract_queries(g, [a.question], batch_size=1)[0]
    g.close()
    index = ConceptIndex(a.artifacts, pins["sapbert"]["revision"])
    features = index.score_note(note, spans, a.question, extracted)
    tok = AutoTokenizer.from_pretrained(pins["reader"]["model"], revision=pins["reader"]["revision"])
    count = lambda text: len(tok.encode(text, add_special_tokens=False))
    if a.policy:
        result = select_refined(note, spans, features["scores"], a.question, count, a.policy,
                                required=features.get("required", []))
    else:
        result = select_spans(note, spans, features["scores"], count, a.fraction, required=features.get("required", []))
    result.update({"extraction": extracted, "features": features, "original_tokens": count(note),
                   "source": str(a.note or a.emr), "source_format": "note" if a.note else "projected_structured_emr",
                   "model_pins": pins})
    # Do not overwrite an existing clinical selection artifact.
    with a.output.open("x") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"Selected {count(result['context'])}/{count(note)} tokens. Output: {a.output}")


if __name__ == "__main__":
    main()
