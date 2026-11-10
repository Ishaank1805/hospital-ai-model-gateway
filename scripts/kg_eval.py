"""Staged, resumable evaluation. See docs/kg-evaluation-plan.md before running."""
from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kg_selector.selection import select_spans

spec = importlib.util.spec_from_file_location("ishaan_metrics", ROOT / "ported/ishaan_12c11da/scripts/selqa_common.py")
C = importlib.util.module_from_spec(spec)
spec.loader.exec_module(C)
PINS = json.loads((ROOT / "kg_selector/models.json").read_text())
SEED = 20261110


def read(path):
    if not Path(path).exists():
        return []
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def append(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def write_new(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def identity(run, stage, **extra):
    append(run / "sessions.jsonl", [{"stage": stage, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                                    "host": socket.gethostname(), "job_id": os.environ.get("SLURM_JOB_ID"),
                                    "source_hashes": {str(p.relative_to(ROOT)): C.sha256_file(p)
                                                      for folder in ("kg_selector", "scripts")
                                                      for p in (ROOT / folder).glob("*.py")}, **extra}])


def records(role):
    name = "calibration" if role == "dev" else role
    lock = json.loads((ROOT / "data/menu_sets.lock.json").read_text())["sets"][name]
    path = ROOT / lock["path"]
    if C.sha256_file(path) != lock["sha256"]:
        raise ValueError("dataset hash mismatch")
    rows = read(path)
    if role == "dev":
        selected = []
        for qtype in sorted({r["qtype"] for r in rows}):
            group = [r for r in rows if r["qtype"] == qtype]
            selected.extend(sorted(group, key=lambda r: hashlib.sha256(r["patient_id"].encode()).hexdigest())[:20])
        rows = selected
    if len({r["patient_id"] for r in rows}) != len(rows):
        raise ValueError("duplicate patients")
    return rows


def token_counter():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(**{"pretrained_model_name_or_path": PINS["reader"]["model"],
                                         "revision": PINS["reader"]["revision"]})
    return lambda t: len(tok.encode(t, add_special_tokens=False))


def cmd_init(a):
    a.run.mkdir(parents=True, exist_ok=False)
    hashes = {str(p.relative_to(ROOT)): C.sha256_file(p)
              for folder in ("kg_selector", "scripts", "ported", "docs")
              for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".md", ".slurm")}
    write_new(a.run / "manifest.json", {"seed": SEED, "models": PINS, "source_hashes": hashes,
                                      "data_lock": json.loads((ROOT / "data/menu_sets.lock.json").read_text()),
                                      "dev_ids": [r["patient_id"] for r in records("dev")],
                                      "plan_sha256": C.sha256_file(ROOT / "docs/kg-evaluation-plan.md")})


def cmd_extract(a):
    from kg_selector.runtime import Generator, extract_queries
    if a.role != "dev" and not (a.run / "frozen.json").exists():
        raise ValueError("freeze development choice before held-out inference")
    rows = records(a.role)
    out = a.run / f"extract-{a.role}-{a.extractor}.jsonl"
    done = {r["patient_id"] for r in read(out)}
    todo = [r for r in rows if r["patient_id"] not in done]
    if not todo:
        return
    model_key = "qwen25" if a.extractor == "original" else a.extractor
    g = Generator(**{"model_id": PINS[model_key]["model"], "revision": PINS[model_key]["revision"]})
    identity(a.run, "extract", role=a.role, extractor=a.extractor, identity=g.identity, batch_size=a.batch_size)
    for start in range(0, len(todo), a.batch_size):
        batch = todo[start:start+a.batch_size]
        t = time.perf_counter()
        got = extract_queries(g, [r["question"] for r in batch], a.extractor == "original", a.batch_size)
        elapsed = time.perf_counter() - t
        append(out, [{"patient_id": r["patient_id"], "extraction": e, "seconds": elapsed / len(batch)}
                     for r, e in zip(batch, got)])
        print(f"extract {a.role} {a.extractor} {start+len(batch)}/{len(todo)} {elapsed:.1f}s", flush=True)
    g.close()


def cmd_features(a):
    from kg_selector.runtime import ConceptIndex
    extractions = {r["patient_id"]: r for r in read(a.run / f"extract-{a.role}-{a.extractor}.jsonl")}
    rows = records(a.role)
    if set(extractions) != {r["patient_id"] for r in rows}:
        raise ValueError("extractions incomplete")
    out = a.run / f"features-{a.role}-{a.extractor}.jsonl"
    done = {r["patient_id"] for r in read(out)}
    if len(done) == len(rows):
        return
    index = ConceptIndex(a.artifacts, PINS["sapbert"]["revision"])
    labels = collections.Counter(str(d.get("label", "")) for _, _, d in index.graph.edges(data=True))
    identity(a.run, "features", role=a.role, extractor=a.extractor,
             artifacts={p.name: C.sha256_file(p) for p in a.artifacts.glob("*.pkl")},
             cui_count=len(index.cuis), graph_nodes=index.graph.number_of_nodes(),
             graph_edges=index.graph.number_of_edges(), relation_counts=dict(labels))
    for n, r in enumerate(rows):
        pid = r["patient_id"]
        if pid in done:
            continue
        t = time.perf_counter()
        spans = [(s, e) for s, e, _ in C.split_sentences(r["note"])]
        features = index.score_note(r["note"], spans, r["question"], extractions[pid]["extraction"])
        append(out, [{"patient_id": pid, "features": features, "seconds": time.perf_counter() - t}])
        if n % 20 == 0:
            print(f"features {a.role} {a.extractor} {n+1}/{len(rows)}", flush=True)


def cmd_contexts(a):
    count = token_counter()
    rows = records(a.role)
    pubmed_path = ROOT / "data/menu_pubmedbert_contexts.jsonl"
    expected_hash = json.loads((ROOT / "data/menu_pubmedbert_contexts.provenance.json").read_text())["sha256"]
    if C.sha256_file(pubmed_path) != expected_hash:
        raise ValueError("PubMedBERT replay context hash mismatch")
    pubmed = {r["patient_id"]: r["context"] for r in read(pubmed_path)}
    frozen = json.loads((a.run / "frozen.json").read_text()) if a.role != "dev" else None
    extractors = ["original", "qwen25", "qwen35"] if not frozen else sorted({"original", frozen["extractor"]})
    features = {key: {r["patient_id"]: r["features"] for r in read(a.run / f"features-{a.role}-{key}.jsonl")}
                for key in extractors}
    expected = {r["patient_id"] for r in rows}
    if any(set(table) != expected for table in features.values()):
        raise ValueError("features incomplete")
    out = a.run / f"contexts-{a.role}.jsonl"
    if out.exists():
        raise ValueError("contexts already exist; never overwrite a stage")
    for r in rows:
        pid, note = r["patient_id"], r["note"]
        contexts = {"full_note": {"context": note}, "pubmedbert_0.5": {"context": pubmed[pid]}}
        old = features["original"][pid]
        contexts["legacy_graph"] = {"context": "\n".join(note[old["spans"][i][0]:old["spans"][i][1]] for i in old["original_kept"]),
                                    "spans": [old["spans"][i] for i in old["original_kept"]]}
        candidates = [(k, f) for k in ("qwen25", "qwen35") for f in (.35, .5, .65)] if not frozen else [(frozen["extractor"], frozen["fraction"])]
        for key, fraction in candidates:
            feat = features[key][pid]
            label = f"kg_{key}_{fraction}"
            contexts[label] = select_spans(note, feat["spans"], feat["scores"], count, fraction,
                                           relative_threshold=frozen["relative_threshold"] if frozen else 0.,
                                           required=feat.get("required", []))
        if frozen:
            feat = features[frozen["extractor"]][pid]
            contexts["no_graph"] = select_spans(note, feat["spans"], feat["no_graph_scores"], count, frozen["fraction"],
                                               relative_threshold=frozen["relative_threshold"], required=feat.get("required", []))
            target = count(contexts[f"kg_{frozen['extractor']}_{frozen['fraction']}"]["context"])
            contexts["random_matched"] = C.random_matched(note, pid, target, count)
            contexts["lead_matched"] = C.lead_matched(note, target, count)
        append(out, [{"patient_id": pid, "qtype": r["qtype"], "method": method,
                      "question": r["question"], "gold": r["answer"], "note_tokens": count(note),
                      "context_tokens": count(c["context"]), **c} for method, c in contexts.items()])
    identity(a.run, "contexts", role=a.role, rows=len(read(out)))


def cmd_answer(a):
    from kg_selector.runtime import Generator
    contexts = validated_contexts(a.run, a.role)
    out = a.run / f"answers-{a.role}-{a.shard}-of-{a.shards}.jsonl"
    done = {(r["patient_id"], r["method"]) for r in read(out)}
    # Content-addressable prompt deduplication within this shard; do not duplicate generations.
    groups = collections.defaultdict(list)
    for r in contexts:
        key = (r["patient_id"], r["method"])
        if int(hashlib.sha256(r["patient_id"].encode()).hexdigest(), 16) % a.shards != a.shard or key in done:
            continue
        prompt = C.build_prompt(r["context"] or C.EMPTY_PLACEHOLDER, r["question"])
        groups[prompt].append(r)
    if not groups:
        return
    g = Generator(PINS["reader"]["model"], PINS["reader"]["revision"])
    identity(a.run, "answer", role=a.role, shard=a.shard, shards=a.shards,
             identity=g.identity, batch_size=a.batch_size, max_new_tokens=100)
    jobs = list(groups.items())
    for start in range(0, len(jobs), a.batch_size):
        batch = jobs[start:start+a.batch_size]
        messages = [[{"role": "system", "content": C.SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
                    for prompt, _ in batch]
        t = time.perf_counter()
        answers = g.generate(messages, max_new_tokens=100, batch_size=a.batch_size)
        elapsed = time.perf_counter() - t
        results = []
        for (_, paired), answer in zip(batch, answers):
            for r in paired:
                results.append({"patient_id": r["patient_id"], "qtype": r["qtype"], "method": r["method"],
                                "answer": answer, "metrics": C.score_answer(answer, r["gold"]),
                                "seconds": elapsed / len(batch)})
        append(out, results)
        print(f"answer {a.role} {a.shard}/{a.shards} {start+len(batch)}/{len(jobs)} {elapsed:.1f}s", flush=True)
    g.close()


def validated_contexts(run, role):
    contexts = read(run / f"contexts-{role}.jsonl")
    methods = {"full_note", "pubmedbert_0.5", "legacy_graph"}
    if role == "dev":
        methods |= {f"kg_{model}_{fraction}" for model in ("qwen25", "qwen35") for fraction in (.35, .5, .65)}
    else:
        frozen = json.loads((run / "frozen.json").read_text())
        methods |= {frozen["method"], "no_graph", "random_matched", "lead_matched"}
    expected = {(r["patient_id"], method) for r in records(role) for method in methods}
    found = {(r["patient_id"], r["method"]) for r in contexts}
    if len(found) != len(contexts) or found != expected:
        raise ValueError(f"contexts incomplete or duplicate: {len(found)}/{len(expected)}")
    return contexts


def summary(run, role):
    contexts = validated_contexts(run, role)
    answers = [r for p in sorted(run.glob(f"answers-{role}-*-of-*.jsonl")) for r in read(p)]
    keyed = {(r["patient_id"], r["method"]): r for r in answers}
    expected = {(r["patient_id"], r["method"]) for r in contexts}
    if len(keyed) != len(answers) or set(keyed) != expected:
        raise ValueError(f"answers incomplete or duplicate: {len(keyed)}/{len(expected)}")
    by_method = collections.defaultdict(list)
    for c in contexts:
        row = keyed[(c["patient_id"], c["method"])]
        full = keyed[(c["patient_id"], "full_note")]
        by_method[c["method"]].append({**c, **row, "delta": row["metrics"]["squad_f1"] - full["metrics"]["squad_f1"]})
    result = {}
    for method, rows in by_method.items():
        def stats(group):
            return {"n": len(group), "f1": sum(r["metrics"]["squad_f1"] for r in group) / len(group),
                    "mean_share": sum(r["context_tokens"] / max(1, r["note_tokens"]) for r in group) / len(group),
                    "reduction_ci": C.paired_bootstrap([1-r["context_tokens"] / max(1, r["note_tokens"]) for r in group],
                                                        [r["qtype"] for r in group], 2000, SEED),
                    "delta": C.paired_bootstrap([r["delta"] for r in group], [r["qtype"] for r in group], 2000, SEED),
                    "large_degradation_rate": sum(r["delta"] < -.25 for r in group) / len(group),
                    "empty_contexts": sum(not r["context"] for r in group),
                    "budget_overflows": sum(r.get("over_budget", False) for r in group),
                    "metrics": {m: sum(r["metrics"][m] for r in group if r["metrics"][m] is not None) / len(group)
                                for m in rows[0]["metrics"] if all(r["metrics"][m] is not None for r in group)}}
        result[method] = {"all": stats(rows), "by_type": {q: stats([r for r in rows if r["qtype"] == q])
                                                         for q in sorted({r["qtype"] for r in rows})}}
    return result


def cmd_report(a):
    result = summary(a.run, a.role)
    write_new(a.run / f"summary-{a.role}.json", result)
    if a.role != "dev":
        chosen = json.loads((a.run / "frozen.json").read_text())["method"]
        answers = [r for path in sorted(a.run.glob(f"answers-{a.role}-*-of-*.jsonl")) for r in read(path)]
        keyed = {(r["patient_id"], r["method"]): r for r in answers}
        selected = [r for r in answers if r["method"] == chosen]
        comparisons = {}
        for baseline in result:
            if baseline == chosen:
                continue
            comparisons[baseline] = C.paired_bootstrap(
                [r["metrics"]["squad_f1"] - keyed[(r["patient_id"], baseline)]["metrics"]["squad_f1"] for r in selected],
                [r["qtype"] for r in selected], 2000, SEED)
        write_new(a.run / f"comparisons-{a.role}.json", comparisons)
    print(json.dumps({k: v["all"] for k, v in result.items()}, indent=2))


def cmd_freeze(a):
    result = summary(a.run, "dev")
    candidates = [(k, v["all"]) for k, v in result.items() if k.startswith("kg_")]
    qualifying = [(k, v) for k, v in candidates if v["delta"]["mean_diff"] >= -.02]
    if qualifying:
        name, stats = min(qualifying, key=lambda kv: (kv[1]["mean_share"], -kv[1]["f1"], kv[0]))
    else:
        name, stats = max(candidates, key=lambda kv: (kv[1]["f1"], -kv[1]["mean_share"], kv[0]))
    _, extractor, fraction = name.split("_")
    write_new(a.run / "frozen.json", {"method": name, "extractor": extractor, "fraction": float(fraction),
                                    "relative_threshold": 0.0,
                                    "development_target_met": bool(qualifying), "development": stats,
                                    "contexts_sha256": C.sha256_file(a.run / "contexts-dev.jsonl"),
                                    "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
    print(name, stats, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["init", "extract", "features", "contexts", "answer", "report", "freeze"])
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--role", choices=["dev", "test", "shift"], default="dev")
    p.add_argument("--extractor", choices=["original", "qwen25", "qwen35"], default="qwen35")
    p.add_argument("--artifacts", type=Path)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    if not 0 <= a.shard < a.shards:
        p.error("invalid shard")
    globals()["cmd_" + a.stage](a)


if __name__ == "__main__":
    main()
