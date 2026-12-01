"""Select source spans from a clinical note or legacy structured EMR on Ada."""
import argparse
import json
from pathlib import Path

from .runtime import ConceptIndex, Generator, ROOT, extract_queries, load_source
from .selection import select_spans


def project_emr(path):
    source = load_source("ported/legacy_54fa835/emr.py", "legacy_emr_adapter")
    sections = source.extract_sections(source.parse_emr_file(path))
    # Keep every dated observation; don't collapse repeated tests to one value.
    chunks = []
    for s in sections:
        value = f" = {s.value}" if s.value else ""
        date = f" [{s.date}]" if s.date else ""
        details = [f"{key}={s.raw[key]}" for key in ("dur", "duration", "unit", "units", "frequency", "route")
                   if s.raw.get(key) not in (None, "")]
        suffix = f" ({'; '.join(details)})" if details else ""
        chunks.append(f"{s.category}: {s.text}{value}{date}{suffix}")
    return "\n".join(chunks)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--note", type=Path)
    source.add_argument("--emr", type=Path)
    p.add_argument("--question", required=True)
    p.add_argument("--artifacts", required=True, type=Path)
    p.add_argument("--extractor", choices=["qwen25", "qwen35"], default="qwen35")
    p.add_argument("--fraction", type=float, default=.5)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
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
