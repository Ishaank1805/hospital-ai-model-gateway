"""Independent refinement study. Never changes the first frozen experiment."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import time

import kg_eval as E
from kg_selector.refinement import POLICIES, select_refined

ROOT, C = E.ROOT, E.C
LOCK = ROOT / "data/kg_refine.lock.json"
PREDICTION_SOURCES = ("kg_selector/refinement.py", "kg_selector/selection.py", "kg_selector/runtime.py",
                      "kg_selector/models.json", "scripts/kg_refine.py")
DEFAULT_POLICIES = ("uniform65", "uniform70", "intent85", "intent90", "blocks70", "intent90_blocks")


def study_policies(run):
    selected = json.loads((run/"manifest.json").read_text())["policies"]
    if any(POLICIES.get(name)!=spec for name,spec in selected.items()):
        raise ValueError("study policy definition changed")
    return selected


def dataset(role):
    meta = json.loads(LOCK.read_text())["sets"][role]
    path = ROOT / meta["path"]
    if C.sha256_file(path) != meta["sha256"]:
        raise ValueError("refinement dataset hash mismatch")
    rows = E.read(path)
    if len(rows) != meta["patients"] or len({r["patient_id"] for r in rows}) != len(rows):
        raise ValueError("incomplete or duplicate refinement patients")
    return rows


def frozen(run):
    value = json.loads((run / "frozen.json").read_text())
    if POLICIES[value["method"]] != value["policy"]:
        raise ValueError("frozen policy definition changed")
    if any(C.sha256_file(ROOT / p) != sha for p,sha in value["source_hashes"].items()):
        raise ValueError("frozen refinement implementation changed")
    return value


def require_freeze(a):
    if a.role == "confirmation":
        frozen(a.run)


def expected_methods(run, role):
    if role == "development":
        return {"full_note", "pubmedbert_0.5", *study_policies(run)}
    return {"full_note", "pubmedbert_0.5", "previous_uniform65", frozen(run)["method"],
            "no_graph", "random_matched", "lead_matched"}


def checked_contexts(run, role):
    rows = E.read(run / f"contexts-{role}.jsonl")
    expected = {(r["patient_id"], method) for r in dataset(role) for method in expected_methods(run, role)}
    found = {(r["patient_id"], r["method"]) for r in rows}
    if len(found) != len(rows) or found != expected:
        raise ValueError("incomplete or duplicate refinement contexts")
    return rows


def cmd_init(a):
    a.run.mkdir(parents=True, exist_ok=False)
    sources = [ROOT / "kg_selector" / n for n in ("refinement.py", "selection.py", "runtime.py", "models.json")]
    sources += [ROOT / "scripts/kg_refine.py", ROOT / "docs/kg-refinement-plan.md", LOCK]
    E.write_new(a.run / "manifest.json", {"study": "independent-refinement", "data": json.loads(LOCK.read_text()),
                                          "models": E.PINS, "policies": {p:POLICIES[p] for p in a.candidates}, "seed": E.SEED,
                                          "source_hashes": {str(p.relative_to(ROOT)): C.sha256_file(p) for p in sources}})


def cmd_prepare(a):
    from kg_selector.runtime import Generator, ConceptIndex, extract_queries
    require_freeze(a)
    rows = dataset(a.role)
    path = a.run / f"extractions-{a.role}.jsonl"
    existing = E.read(path)
    done = {r["patient_id"] for r in existing}
    if len(done) != len(existing) or not done <= {r["patient_id"] for r in rows}:
        raise ValueError("duplicate or unexpected extractions")
    todo = [r for r in rows if r["patient_id"] not in done]
    if todo:
        g = Generator(E.PINS["qwen25"]["model"], E.PINS["qwen25"]["revision"])
        E.identity(a.run, "refinement-extraction", role=a.role, identity=g.identity, batch_size=4)
        for start in range(0, len(todo), 4):
            batch = todo[start:start+4]
            t = time.perf_counter()
            values = extract_queries(g, [r["question"] for r in batch], batch_size=4)
            assert len(values) == len(batch)
            seconds = (time.perf_counter()-t) / len(batch)
            E.append(path, [{"patient_id": r["patient_id"], "extraction": value, "seconds": seconds}
                            for r, value in zip(batch, values)])
            print(f"extract {a.role} {start+len(batch)}/{len(todo)}", flush=True)
        g.close()
    extracted = {r["patient_id"]: r["extraction"] for r in E.read(path)}
    out = a.run / f"features-{a.role}.jsonl"
    existing = E.read(out)
    done = {r["patient_id"] for r in existing}
    if len(done) != len(existing) or not done <= set(extracted):
        raise ValueError("duplicate or unexpected features")
    if len(done) == len(rows):
        return
    expected_artifacts = json.loads((ROOT/"kg_selector/artifacts.json").read_text())
    if any(C.sha256_file(a.artifacts/name)!=sha for name,sha in expected_artifacts.items()):
        raise ValueError("concept artifact hash mismatch")
    index = ConceptIndex(a.artifacts, E.PINS["sapbert"]["revision"])
    E.identity(a.run, "refinement-features", role=a.role,
               artifacts={p.name: C.sha256_file(p) for p in a.artifacts.glob("*.pkl")})
    for n, r in enumerate(rows):
        pid = r["patient_id"]
        if pid in done:
            continue
        t = time.perf_counter()
        spans = [(s,e) for s,e,_ in C.split_sentences(r["note"])]
        features = index.score_note(r["note"], spans, r["question"], extracted[pid])
        E.append(out, [{"patient_id": pid, "features": features, "seconds": time.perf_counter()-t}])
        if n % 20 == 0:
            print(f"features {a.role} {n+1}/{len(rows)}", flush=True)


def cmd_contexts(a):
    require_freeze(a)
    rows = dataset(a.role)
    loaded = E.read(a.run / f"features-{a.role}.jsonl")
    features = {r["patient_id"]: r["features"] for r in loaded}
    if len(features) != len(loaded) or set(features) != {r["patient_id"] for r in rows}:
        raise ValueError("features incomplete or duplicate")
    pm_path = ROOT / "data/menu_pubmedbert_contexts.jsonl"
    if C.sha256_file(pm_path) != json.loads((ROOT / "data/menu_pubmedbert_contexts.provenance.json").read_text())["sha256"]:
        raise ValueError("PubMedBERT context hash mismatch")
    pubmed = {r["patient_id"]: r["context"] for r in E.read(pm_path)}
    count = E.token_counter()
    chosen = frozen(a.run)["method"] if a.role == "confirmation" else None
    out = a.run / f"contexts-{a.role}.jsonl"
    if out.exists():
        raise FileExistsError(out)
    for r in rows:
        pid, note = r["patient_id"], r["note"]
        f = features[pid]
        contexts = {"full_note": {"context": note}, "pubmedbert_0.5": {"context": pubmed[pid]}}
        def select(policy, scores):
            return select_refined(note, f["spans"], scores, r["question"], count, policy,
                                  required=f.get("required", []))
        if chosen is None:
            contexts.update({p: select(p, f["scores"]) for p in study_policies(a.run)})
        else:
            contexts["previous_uniform65"] = select("uniform65", f["scores"])
            contexts[chosen] = select(chosen, f["scores"])
            contexts["no_graph"] = select(chosen, f["no_graph_scores"])
            target = count(contexts[chosen]["context"])
            contexts["random_matched"] = C.random_matched(note, pid, target, count)
            contexts["lead_matched"] = C.lead_matched(note, target, count)
        for method, value in contexts.items():
            if "spans" in value and value["context"] != "\n".join(note[s:e] for s,e in value["spans"]):
                raise ValueError("source fidelity failed")
        E.append(out, [{"patient_id": pid, "qtype": r["qtype"], "question": r["question"], "gold": r["answer"],
                       "method": method, "note_tokens": count(note), "context_tokens": count(value["context"]), **value}
                      for method,value in contexts.items()])
    checked_contexts(a.run, a.role)
    E.identity(a.run, "refinement-contexts", role=a.role, count=len(rows))


def cmd_answer(a):
    from kg_selector.runtime import Generator
    require_freeze(a)
    contexts = checked_contexts(a.run, a.role)
    out = a.run / f"answers-{a.role}.jsonl"
    old = E.read(out)
    done = {(r["patient_id"], r["method"]) for r in old}
    expected = {(r["patient_id"], r["method"]) for r in contexts}
    if len(done) != len(old) or not done <= expected:
        raise ValueError("duplicate or unexpected answers")
    groups = collections.defaultdict(list)
    for r in contexts:
        if (r["patient_id"], r["method"]) not in done:
            groups[C.build_prompt(r["context"] or C.EMPTY_PLACEHOLDER, r["question"])].append(r)
    if not groups:
        return
    g = Generator(E.PINS["reader"]["model"], E.PINS["reader"]["revision"])
    signature = {"contexts_sha256": C.sha256_file(a.run / f"contexts-{a.role}.jsonl"),
                 "reader": g.identity, "batch_size": 8, "max_new_tokens": 100}
    sigfile = a.run / f"answer-inputs-{a.role}.json"
    if sigfile.exists():
        if json.loads(sigfile.read_text()) != signature:
            raise ValueError("cannot mix different answer inputs/stacks")
    else:
        E.write_new(sigfile, signature)
    E.identity(a.run, "refinement-answer", role=a.role, **signature)
    jobs = list(groups.items())
    for start in range(0, len(jobs), 8):
        batch = jobs[start:start+8]
        messages = [[{"role": "system", "content": C.SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
                    for prompt,_ in batch]
        t = time.perf_counter()
        answers = g.generate(messages, max_new_tokens=100, batch_size=8)
        assert len(answers) == len(batch)
        elapsed = (time.perf_counter()-t) / len(batch)
        E.append(out, [{"patient_id": r["patient_id"], "qtype": r["qtype"], "method": r["method"],
                        "answer": answer, "metrics": C.score_answer(answer, r["gold"]), "seconds": elapsed}
                       for (_, paired), answer in zip(batch, answers) for r in paired])
        print(f"answer {a.role} {start+len(batch)}/{len(jobs)}", flush=True)
    g.close()


def cmd_reuse(a):
    """Reuse exact development prompts from the same reader stack, with provenance."""
    if a.role!="development" or a.source_run is None:
        raise ValueError("reuse requires a source development run")
    current = checked_contexts(a.run,a.role)
    previous = checked_contexts(a.source_run,a.role)
    old_answers = E.read(a.source_run/f"answers-{a.role}.jsonl")
    old_keyed = {(r["patient_id"],r["method"]):r for r in old_answers}
    if len(old_keyed)!=len(old_answers) or set(old_keyed)!={(r["patient_id"],r["method"]) for r in previous}:
        raise ValueError("source answers incomplete or duplicate")
    source_signature = json.loads((a.source_run/f"answer-inputs-{a.role}.json").read_text())
    if source_signature["contexts_sha256"]!=C.sha256_file(a.source_run/f"contexts-{a.role}.jsonl"):
        raise ValueError("source contexts changed")
    source_manifest = json.loads((a.source_run/"manifest.json").read_text())
    if source_manifest["source_hashes"]["kg_selector/runtime.py"]!=C.sha256_file(ROOT/"kg_selector/runtime.py"):
        raise ValueError("source generation implementation changed")
    if source_signature["reader"]["model"]!=E.PINS["reader"]["model"] or source_signature["reader"]["revision"]!=E.PINS["reader"]["revision"]:
        raise ValueError("source reader differs")
    if source_signature["batch_size"]!=8 or source_signature["max_new_tokens"]!=100:
        raise ValueError("source generation protocol differs")
    def key(r):
        return (r["patient_id"],C.build_prompt(r["context"] or C.EMPTY_PLACEHOLDER,r["question"]),r["gold"])
    cache = {key(r):old_keyed[r["patient_id"],r["method"]] for r in previous}
    signature = {**source_signature,"contexts_sha256":C.sha256_file(a.run/f"contexts-{a.role}.jsonl")}
    signature_path = a.run/f"answer-inputs-{a.role}.json"
    if signature_path.exists():
        if json.loads(signature_path.read_text())!=signature:
            raise ValueError("cannot mix cached answer protocols")
    else:
        E.write_new(signature_path,signature)
    out = a.run/f"answers-{a.role}.jsonl"
    existing = E.read(out)
    done = {(r["patient_id"],r["method"]) for r in existing}
    if len(done)!=len(existing):
        raise ValueError("duplicate cached answers")
    reused = []
    for r in current:
        if (r["patient_id"],r["method"]) in done or key(r) not in cache:
            continue
        old = cache[key(r)]
        reused.append({**old,"patient_id":r["patient_id"],"qtype":r["qtype"],"method":r["method"],
                       "seconds_scope":"Source generation time; prediction reused without another generation",
                       "reused_from":{"run":str(a.source_run),"patient_id":old["patient_id"],"method":old["method"]}})
    E.append(out,reused)
    E.identity(a.run,"refinement-cache",source_run=str(a.source_run),rows=len(reused),
               source_answers_sha256=C.sha256_file(a.source_run/f"answers-{a.role}.jsonl"))
    print(f"Reused {len(reused)} identical development prompts",flush=True)


def summarize(run, role):
    contexts = checked_contexts(run, role)
    answers = E.read(run / f"answers-{role}.jsonl")
    keyed = {(r["patient_id"],r["method"]):r for r in answers}
    if len(keyed) != len(answers) or set(keyed) != {(r["patient_id"],r["method"]) for r in contexts}:
        raise ValueError("answers incomplete or duplicate")
    groups = collections.defaultdict(list)
    for c in contexts:
        a = keyed[c["patient_id"],c["method"]]
        delta = a["metrics"]["squad_f1"] - keyed[c["patient_id"],"full_note"]["metrics"]["squad_f1"]
        groups[c["method"]].append({**c, **a, "delta": delta})
    def stats(rows):
        return {"n":len(rows), "f1":sum(r["metrics"]["squad_f1"] for r in rows)/len(rows),
                "mean_share":sum(r["context_tokens"]/max(1,r["note_tokens"]) for r in rows)/len(rows),
                "delta":C.paired_bootstrap([r["delta"] for r in rows],[r["qtype"] for r in rows],2000,E.SEED),
                "reduction_ci":C.paired_bootstrap([1-r["context_tokens"]/max(1,r["note_tokens"]) for r in rows],[r["qtype"] for r in rows],2000,E.SEED),
                "large_degradation_rate":sum(r["delta"]<-.25 for r in rows)/len(rows),
                "empty_contexts":sum(not r["context"] for r in rows),
                "budget_overflows":sum(r.get("over_budget",False) for r in rows),
                "metrics":{m:sum(r["metrics"][m] for r in rows)/len(rows) for m in rows[0]["metrics"]
                           if all(r["metrics"][m] is not None for r in rows)}}
    return {method:{"all":stats(rows),"by_type":{q:stats([r for r in rows if r["qtype"]==q])
                                                for q in sorted({r["qtype"] for r in rows})}}
            for method,rows in groups.items()}


def cmd_report(a):
    result = summarize(a.run,a.role)
    E.write_new(a.run/f"summary-{a.role}.json", result)
    if a.role == "confirmation":
        chosen = frozen(a.run)["method"]
        answers = E.read(a.run/f"answers-{a.role}.jsonl")
        keyed = {(r["patient_id"],r["method"]):r for r in answers}
        selected = [r for r in answers if r["method"]==chosen]
        comparisons = {method:C.paired_bootstrap(
            [r["metrics"]["squad_f1"]-keyed[r["patient_id"],method]["metrics"]["squad_f1"] for r in selected],
            [r["qtype"] for r in selected],2000,E.SEED) for method in result if method!=chosen}
        E.write_new(a.run/"comparisons-confirmation.json",comparisons)
    print(json.dumps({k:v["all"] for k,v in result.items()},indent=2),flush=True)


def cmd_freeze(a):
    result = summarize(a.run,"development")
    eligible = [(p,result[p]["all"]) for p in study_policies(a.run)
                if result[p]["all"]["delta"]["ci_low"]>-.02 and 1-result[p]["all"]["mean_share"]>=.30]
    if not eligible:
        E.write_new(a.run/"selection-failed.json",{"reason":"No development policy met both confidence-bound quality and mean reduction targets.","candidates":result})
        raise SystemExit("No policy qualifies. Confirmation remains untouched.")
    name,stats = min(eligible,key=lambda item:(item[1]["mean_share"],-item[1]["f1"],item[0]))
    E.write_new(a.run/"frozen.json",{"method":name,"policy":POLICIES[name],"development":stats,
                                    "source_hashes":{p:C.sha256_file(ROOT/p) for p in PREDICTION_SOURCES},
                                    "contexts_sha256":C.sha256_file(a.run/"contexts-development.jsonl"),
                                    "frozen_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})
    print(name,stats,flush=True)


def cmd_nominate(a):
    """Freeze an explicitly unqualified candidate for an independent uncertainty test."""
    if a.source_run is None or a.role!="development":
        raise ValueError("nomination requires a completed development source")
    if any(a.run.glob("*confirmation*.jsonl")):
        raise ValueError("cannot nominate after confirmation has started")
    result = summarize(a.source_run,"development")
    candidates = [(p,result[p]["all"]) for p in study_policies(a.source_run)
                  if result[p]["all"]["delta"]["mean_diff"]>=-.02 and 1-result[p]["all"]["mean_share"]>=.30]
    if not candidates:
        raise SystemExit("No candidate meets even the development point-estimate targets")
    name,stats = min(candidates,key=lambda item:(-item[1]["f1"],item[1]["mean_share"],item[0]))
    if name not in study_policies(a.run):
        raise ValueError("nominated policy is absent from the target study")
    E.write_new(a.run/"frozen.json",{"method":name,"policy":POLICIES[name],"development":stats,
              "status":"Unqualified development candidate; independent confirmation is required",
              "development_confidence_gate_passed":stats["delta"]["ci_low"]>-.02,
              "nomination_rule":"Highest development F1 among point-loss <=0.02 and mean reduction >=30%; ties smaller share then name",
              "development_source":str(a.source_run),
              "development_answers_sha256":C.sha256_file(a.source_run/"answers-development.jsonl"),
              "source_hashes":{p:C.sha256_file(ROOT/p) for p in PREDICTION_SOURCES},
              "final_success_rule":"All 1920 confirmation patients; lower paired 95% F1 CI > -0.02 and mean reduction >=30%; no retuning",
              "frozen_utc":time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())})
    print(name,stats,"NOT A PRESERVATION CLAIM",flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("init","prepare","contexts","reuse","answer","report","freeze","nominate"))
    p.add_argument("--run",type=Path,required=True)
    p.add_argument("--role",choices=("development","confirmation"),default="development")
    p.add_argument("--artifacts",type=Path,default=Path("artifacts"))
    p.add_argument("--candidates",nargs="+",choices=tuple(POLICIES),default=DEFAULT_POLICIES)
    p.add_argument("--source-run",type=Path)
    a = p.parse_args()
    globals()["cmd_"+a.stage](a)


if __name__ == "__main__":
    main()
