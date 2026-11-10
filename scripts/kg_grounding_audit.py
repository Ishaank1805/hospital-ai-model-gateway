"""Partial silver-target audit; never treats unlabelled mentions as false positives."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import pickle
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kg_selector.mention_grounding import normalized, sha256


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def audit(documents, targets, aliases):
    if len({d["doc_id"] for d in documents}) != len(documents) or len({d["doc_id"] for d in targets}) != len(targets):
        raise ValueError("duplicate audit IDs")
    documents = {d["doc_id"]: d for d in documents}
    if set(documents) != {d["doc_id"] for d in targets}:
        raise ValueError("audit document/target mismatch")
    counts = Counter()
    details = []
    budgets = defaultdict(list)
    for row in targets:
        d = documents[row["doc_id"]]
        area = d["metadata"]["audit_sentence"]
        mentions = [m for m in d["mentions"] if area["start"] <= m["start"] and m["end"] <= area["end"]]
        neural = [m for m in mentions if set(m["sources"]) - {"dictionary"}]
        sentence_cuis = {c["cui"] for s in d["sentences"]
                         if s["start"] < area["end"] and area["start"] < s["end"]
                         for c in s.get("whole_sentence_cuis", [])}
        pools = {"whole_sentence_at20": sentence_cuis}
        for name, spans in (("ner", neural), ("union", mentions)):
            for k in (1, 5):
                pools[f"{name}_at{k}"] = {c["cui"] for m in spans for c in m["candidate_cuis"][:k]}
        for name, pool in pools.items():
            budgets[name].append(len(pool))
        counts["candidate_spans"] += len(mentions)
        counts["ner_candidate_spans"] += len(neural)
        for t in row["targets"]:
            assert d["text"][t["start"]:t["end"]] == t["text"]
            expected = aliases.get(normalized(t["text"]), set())
            item = {"doc_id": row["doc_id"], **t, "vocabulary_cuis": sorted(expected)}
            counts["targets"] += 1
            for name, spans in (("ner", neural), ("union", mentions)):
                exact = [m for m in spans if (m["start"], m["end"]) == (t["start"], t["end"])]
                overlap = [m for m in spans if m["start"] < t["end"] and t["start"] < m["end"]]
                for kind, matched in (("exact", exact), ("overlap", overlap)):
                    item[f"{name}_{kind}"] = bool(matched)
                    counts[f"{name}_{kind}"] += bool(matched)
                for flag, expected_flag in t.get("expected_context_flags", {}).items():
                    counts[f"{name}_{flag}_checks"] += 1
                    hit = bool(exact) and all(m["context_flags"][flag] == expected_flag for m in exact)
                    item[f"{name}_{flag}_correct"] = hit
                    counts[f"{name}_{flag}_correct"] += hit
                if expected:
                    for k in (1, 5):
                        hit = bool(expected & {c["cui"] for m in exact for c in m["candidate_cuis"][:k]})
                        item[f"{name}_exact_link_at{k}"] = hit
                        counts[f"{name}_exact_link_at{k}"] += hit
            if expected:
                counts["vocabulary_covered_targets"] += 1
                counts["ambiguous_vocabulary_targets"] += len(expected) > 1
                for name, pool in pools.items():
                    item[name] = bool(expected & pool)
                    counts[name] += item[name]
            details.append(item)
    return {"documents": len(documents), "counts": dict(counts),
            "mean_unique_candidate_cuis_per_audit_sentence": {k: sum(v)/len(v) for k,v in budgets.items()},
            "limits": ["Partial assistant silver targets, not clinician gold; no precision estimate.",
                       "CUI checks conditional on exact target aliases in supplied vocabulary; any ambiguous alias CUI counts.",
                       "Alias union is vocabulary-assisted; NER-only is reported separately.",
                       "Unequal candidate budgets; overlap is diagnostic and does not establish correct mention boundaries.",
                       "No QA, graph retrieval, or compaction-quality claim follows from this audit."],
            "targets": details}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--artifacts", type=Path, required=True)
    a = p.parse_args()
    targets = read(a.run/"silver-targets.jsonl")
    wanted = {normalized(t["text"]) for d in targets for t in d["targets"]}
    path = a.artifacts/"sm_t047_cui_aui_eng.pkl"
    expected = json.loads((ROOT/"kg_selector/artifacts.json").read_text())[path.name]
    if sha256(path) != expected:
        raise ValueError("unrecognized vocabulary")
    aliases = defaultdict(set)
    with path.open("rb") as f:
        vocabulary = pickle.load(f)  # Pinned trusted project artifact.
    for cui, entries in vocabulary.items():
        for _, name in entries:
            key = normalized(name)
            if key in wanted:
                aliases[key].add(cui)
    result = audit(read(a.run/"linked.jsonl"), targets, aliases)
    result["input_hashes"] = {name: sha256(a.run/name) for name in
                              ("probe-documents.jsonl", "silver-targets.jsonl", "extracted.jsonl", "linked.jsonl")}
    result["vocabulary_sha256"] = expected
    with (a.run/"audit.json").open("x") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k:v for k,v in result.items() if k != "targets"}, indent=2))


if __name__ == "__main__":
    main()
