"""Staged mention-selector study; see docs/kg-mention-plan.md."""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import shutil
import time

import kg_eval as E
from kg_selector.mention_selection import POLICIES, clinical_mention, features, select

ROOT, C = E.ROOT, E.C
LOCK = ROOT/"data/kg_mention.lock.json"
SOURCES = ("kg_selector/mention_selection.py", "kg_selector/mention_grounding.py", "kg_selector/selection.py",
           "kg_selector/refinement.py", "kg_selector/runtime.py", "kg_selector/models.json", "scripts/kg_mention_eval.py",
           "ported/ishaan_12c11da/scripts/selqa_common.py", "kg_selector/__main__.py")
CANDIDATES = ("conservative65", "conservative63", "conservative60")


def dataset(role):
    meta = json.loads(LOCK.read_text())["sets"][role]
    path = ROOT/meta["path"]
    if C.sha256_file(path) != meta["sha256"]:
        raise ValueError("dataset changed")
    rows = E.read(path)
    if len(rows) != meta["patients"] or len({r["patient_id"] for r in rows}) != len(rows):
        raise ValueError("incomplete/duplicate dataset")
    return rows


def source_hashes():
    return {p:C.sha256_file(ROOT/p) for p in SOURCES}


def guard(a):
    manifest = json.loads((a.run/"manifest.json").read_text())
    if manifest["sources"] != source_hashes() or manifest["data"] != json.loads(LOCK.read_text()):
        raise ValueError("study prediction sources or data changed; create a new run")
    if any(POLICIES.get(name)!=spec for name,spec in manifest["policies"].items()):
        raise ValueError("study policy changed")
    if a.role == "confirmation":
        frozen = json.loads((a.run/"frozen.json").read_text())
        if frozen["sources"] != source_hashes() or frozen["policy"] != POLICIES[frozen["method"]]:
            raise ValueError("frozen policy/source changed")


def init(a):
    a.run.mkdir(parents=True,exist_ok=False)
    E.write_new(a.run/"manifest.json",{"study":"mention-concept-set compaction", "data":json.loads(LOCK.read_text()),
                                      "sources":source_hashes(), "policies":{p:POLICIES[p] for p in CANDIDATES}, "models":E.PINS,
                                      "protocol_sha256":C.sha256_file(ROOT/"docs/kg-mention-plan.md"), "seed":E.SEED})
    for p in (*SOURCES,"docs/kg-mention-plan.md","data/kg_mention.lock.json","requirements-mentions.lock","requirements-kg.lock"):
        target = a.run/"source"/p; target.parent.mkdir(parents=True,exist_ok=True); shutil.copyfile(ROOT/p,target)


def cpu(a):
    from kg_selector.mention_grounding import AliasLexicon, ClinicalMentionExtractor
    guard(a)
    rows = dataset(a.role)
    path = a.run/f"mentions-{a.role}.jsonl.gz"
    if path.exists(): raise FileExistsError(path)
    extractor = ClinicalMentionExtractor(AliasLexicon.from_artifacts(a.artifacts))
    E.identity(a.run,"mention-cpu",role=a.role,identity=extractor.identity)
    with gzip.open(path,"xt") as f:
        for i,r in enumerate(rows):
            value = {"patient_id":r["patient_id"], "note":extractor(r["note"],r["patient_id"]+":note"),
                     "query":extractor(r["question"],r["patient_id"]+":query")}
            f.write(json.dumps(value,ensure_ascii=False)+"\n")
            if i%20==0: print(f"cpu {a.role} {i+1}/{len(rows)}",flush=True)


def encode(a):
    from kg_selector.runtime import ConceptIndex
    guard(a)
    rows = dataset(a.role)
    inp = a.run/f"mentions-{a.role}.jsonl.gz"
    with gzip.open(inp,"rt") as f: documents = [json.loads(line) for line in f]
    if [d["patient_id"] for d in documents] != [r["patient_id"] for r in rows]:
        raise ValueError("incomplete mention input")
    out = a.run/f"features-{a.role}.jsonl"
    if out.exists(): raise FileExistsError(out)
    expected = json.loads((ROOT/"kg_selector/artifacts.json").read_text())
    if any(C.sha256_file(a.artifacts/name)!=sha for name,sha in expected.items()):
        raise ValueError("concept artifact changed")
    index = ConceptIndex(a.artifacts,E.PINS["sapbert"]["revision"])
    texts = sorted({m["link_text"] for d in documents for kind in ("note","query")
                    for m in d[kind]["mentions"] if clinical_mention(m)})
    candidates = {}
    for start in range(0,len(texts),512):
        batch = texts[start:start+512]
        found = index.search(index.encode(batch),3)
        candidates.update({text:[{"cui":c,"score":score,"in_graph":index.graph.has_node(c)} for c,score in values]
                           for text,values in zip(batch,found)})
        print(f"encode {a.role} {min(start+512,len(texts))}/{len(texts)}",flush=True)
    E.write_new(a.run/f"candidate-cache-{a.role}.json",candidates)
    for i,(d,r) in enumerate(zip(documents,rows)):
        if d["note"]["text"]!=r["note"] or d["query"]["text"]!=r["question"]:
            raise ValueError("mention source mismatch")
        for kind in ("note","query"):
            for m in d[kind]["mentions"]:
                m["candidate_cuis"] = candidates.get(m["link_text"],[])
        f = features(d["note"],d["query"],index.neighbors)
        E.append(out,[{"patient_id":r["patient_id"],"features":f}])
        if i%20==0: print(f"features {a.role} {i+1}/{len(rows)}",flush=True)
    E.identity(a.run,"mention-features",role=a.role,input_sha256=C.sha256_file(inp),unique_mentions=len(texts),
               artifacts=expected,gpu=index.torch.cuda.get_device_name(),pooling="supplied-index-compatible pooler")


def methods(a):
    if a.role == "development":
        candidates=json.loads((a.run/"manifest.json").read_text())["policies"]
        return {"full_note","pubmedbert_0.5",*candidates}
    chosen = json.loads((a.run/"frozen.json").read_text())["method"]
    return {"full_note",chosen,"no_graph","lexical_only","random_matched","lead_matched"}


def checked(a,kind):
    rows = E.read(a.run/f"{kind}-{a.role}.jsonl")
    expected = {(r["patient_id"],m) for r in dataset(a.role) for m in methods(a)}
    if len(rows)!=len(expected) or {(r["patient_id"],r["method"]) for r in rows} != expected:
        raise ValueError(f"incomplete/duplicate {kind}")
    return rows


def contexts(a):
    guard(a)
    rows = dataset(a.role)
    loaded = E.read(a.run/f"features-{a.role}.jsonl")
    by_id = {r["patient_id"]:r["features"] for r in loaded}
    if len(by_id)!=len(loaded) or set(by_id)!={r["patient_id"] for r in rows}:
        raise ValueError("features incomplete/duplicate")
    count = E.token_counter()
    pm = {}
    if a.role == "development":
        path = ROOT/"data/menu_pubmedbert_contexts.jsonl"
        if C.sha256_file(path)!=json.loads((ROOT/"data/menu_pubmedbert_contexts.provenance.json").read_text())["sha256"]:
            raise ValueError("PubMedBERT replay changed")
        pm = {r["patient_id"]:r["context"] for r in E.read(path)}
    out = a.run/f"contexts-{a.role}.jsonl"
    if out.exists(): raise FileExistsError(out)
    for r in rows:
        pid,note,question = r["patient_id"],r["note"],r["question"]
        f = by_id[pid]
        values = {"full_note":{"context":note}}
        if a.role == "development":
            values["pubmedbert_0.5"]={"context":pm[pid]}
            candidates=json.loads((a.run/"manifest.json").read_text())["policies"]
            values.update({p:select(note,question,f,count,p) for p in candidates})
        else:
            chosen = json.loads((a.run/"frozen.json").read_text())["method"]
            values[chosen]=select(note,question,f,count,chosen)
            values["no_graph"]=select(note,question,f,count,chosen,use_graph=False)
            values["lexical_only"]=select(note,question,f,count,chosen,lexical_only=True)
            target = count(values[chosen]["context"])
            sentences = [(s,e,note[s:e]) for s,e in f["spans"]]
            order = list(range(len(sentences)))
            C.patient_rng(pid,"random_matched").shuffle(order)
            values["random_matched"]=C._fill_to_nearest(note,order,sentences,target,count,False)
            values["lead_matched"]=C._fill_to_nearest(note,list(range(len(sentences))),sentences,target,count,True)
        for value in values.values():
            if "spans" in value and value["context"]!="\n".join(note[s:e] for s,e in value["spans"]):
                raise ValueError("source fidelity failed")
        E.append(out,[{"patient_id":pid,"question":question,"gold":r["answer"],"qtype":r["qtype"],
                       "band":r.get("band","development"),"method":m,"note_tokens":count(note),
                       "context_tokens":count(v["context"]),**v} for m,v in values.items()])
    checked(a,"contexts")


def answer(a):
    from kg_selector.runtime import Generator
    guard(a)
    rows = checked(a,"contexts")
    out = a.run/f"answers-{a.role}.jsonl"
    old = E.read(out); done = {(r["patient_id"],r["method"]) for r in old}
    expected = {(r["patient_id"],r["method"]) for r in rows}
    if len(done)!=len(old) or not done <= expected: raise ValueError("unexpected/duplicate answers")
    jobs = defaultdict(list)
    for r in rows:
        if (r["patient_id"],r["method"]) not in done:
            jobs[C.build_prompt(r["context"] or C.EMPTY_PLACEHOLDER,r["question"])].append(r)
    if not jobs: return
    g = Generator(E.PINS["reader"]["model"],E.PINS["reader"]["revision"])
    signature = {"contexts_sha256":C.sha256_file(a.run/f"contexts-{a.role}.jsonl"),"reader":g.identity,
                 "batch_size":8,"max_new_tokens":100}
    path = a.run/f"answer-inputs-{a.role}.json"
    if path.exists():
        if json.loads(path.read_text()) != signature: raise ValueError("cannot mix answer stacks")
    else: E.write_new(path,signature)
    jobs = list(jobs.items())
    for start in range(0,len(jobs),8):
        batch = jobs[start:start+8]
        messages = [[{"role":"system","content":C.SYSTEM_PROMPT},{"role":"user","content":prompt}] for prompt,_ in batch]
        t = time.perf_counter();answers = g.generate(messages,max_new_tokens=100,batch_size=8)
        if len(answers)!=len(batch): raise ValueError("reader output count mismatch")
        elapsed = (time.perf_counter()-t)/len(batch)
        E.append(out,[{"patient_id":r["patient_id"],"method":r["method"],"qtype":r["qtype"],"band":r["band"],
                       "answer":text,"metrics":C.score_answer(text,r["gold"]),"seconds":elapsed}
                      for (_,paired),text in zip(batch,answers) for r in paired])
        print(f"answer {a.role} {start+len(batch)}/{len(jobs)}",flush=True)
    g.close(); checked(a,"answers")


def reuse(a):
    """Development-only exact prompt cache; the reader stack must match at generation."""
    guard(a)
    if a.role!="development" or a.source_run is None:raise ValueError("reuse needs a source development run")
    source_manifest=json.loads((a.source_run/"manifest.json").read_text())
    signature=json.loads((a.source_run/"answer-inputs-development.json").read_text())
    source_contexts=E.read(a.source_run/"contexts-development.jsonl")
    source_answers=E.read(a.source_run/"answers-development.jsonl")
    if signature["contexts_sha256"]!=C.sha256_file(a.source_run/"contexts-development.jsonl"):
        raise ValueError("source cache contexts changed")
    if (source_manifest["models"]["reader"]!=E.PINS["reader"] or signature["batch_size"]!=8 or
            signature["max_new_tokens"]!=100 or source_manifest["sources"]["kg_selector/runtime.py"]!=C.sha256_file(ROOT/"kg_selector/runtime.py")):
        raise ValueError("source reader protocol differs")
    expected_helper=json.loads((ROOT/"ported/ishaan_12c11da/provenance.json").read_text())["files"]["ported/ishaan_12c11da/scripts/selqa_common.py"]["sha256"]
    if C.sha256_file(ROOT/"ported/ishaan_12c11da/scripts/selqa_common.py")!=expected_helper:
        raise ValueError("reader prompt/scoring helper changed")
    if "RTX 2080 Ti" not in signature["reader"].get("gpu",""):
        raise ValueError("development cache must use the allowed RTX2080Ti reader stack")
    expected={(r["patient_id"],m) for r in dataset("development") for m in {"full_note","pubmedbert_0.5",*source_manifest["policies"]}}
    old={(r["patient_id"],r["method"]):r for r in source_answers}
    if len(old)!=len(source_answers) or set(old)!=expected or len(source_contexts)!=len(expected) or {(r["patient_id"],r["method"]) for r in source_contexts}!=expected:
        raise ValueError("source development cache incomplete/duplicate")
    key=lambda r:(r["patient_id"],C.build_prompt(r["context"] or C.EMPTY_PLACEHOLDER,r["question"]),r["gold"])
    cache={key(r):old[r["patient_id"],r["method"]] for r in source_contexts}
    current=checked(a,"contexts")
    out=a.run/"answers-development.jsonl";existing=E.read(out)
    done={(r["patient_id"],r["method"]) for r in existing}
    if len(done)!=len(existing):raise ValueError("duplicate reused answers")
    reused=[]
    for r in current:
        if (r["patient_id"],r["method"]) not in done and key(r) in cache:
            previous=cache[key(r)]
            reused.append({**previous,"method":r["method"],"band":r["band"],"qtype":r["qtype"],
                           "seconds_scope":"Source generation time; exact development prompt reused",
                           "reused_from":{"run":str(a.source_run),"patient_id":r["patient_id"],"method":previous["method"]}})
    signature={**signature,"contexts_sha256":C.sha256_file(a.run/"contexts-development.jsonl")}
    path=a.run/"answer-inputs-development.json"
    if path.exists():
        if json.loads(path.read_text())!=signature:raise ValueError("different cached reader inputs")
    else:E.write_new(path,signature)
    E.append(out,reused)
    E.identity(a.run,"exact-development-cache",source_run=str(a.source_run),rows=len(reused),
               source_answers_sha256=C.sha256_file(a.source_run/"answers-development.jsonl"))
    print("Reused",len(reused),"exact development prompts",flush=True)


def summary(a):
    contexts = checked(a,"contexts");answers = checked(a,"answers")
    keyed = {(r["patient_id"],r["method"]):r for r in answers}
    groups = defaultdict(list)
    for r in contexts:
        value = keyed[r["patient_id"],r["method"]]
        delta = value["metrics"]["squad_f1"]-keyed[r["patient_id"],"full_note"]["metrics"]["squad_f1"]
        groups[r["method"]].append({**r,**value,"delta":delta})
    def stats(rows):
        strata = [r["band"]+":"+r["qtype"] for r in rows]
        return {"n":len(rows),"f1":sum(r["metrics"]["squad_f1"] for r in rows)/len(rows),
                "mean_share":sum(r["context_tokens"]/max(1,r["note_tokens"]) for r in rows)/len(rows),
                "delta":C.paired_bootstrap([r["delta"] for r in rows],strata,2000,E.SEED),
                "large_degradation_rate":sum(r["delta"]<-.25 for r in rows)/len(rows),
                "fallbacks":sum(bool(r.get("fallback")) for r in rows),
                "budget_overflows":sum(r.get("over_budget",False) for r in rows),
                "metrics":{m:sum(r["metrics"][m] for r in rows)/len(rows) for m in rows[0]["metrics"]
                           if all(r["metrics"][m] is not None for r in rows)}}
    return {m:{"all":stats(rows),"by_type":{q:stats([r for r in rows if r["qtype"]==q]) for q in sorted({r["qtype"] for r in rows})},
               "by_band":{q:stats([r for r in rows if r["band"]==q]) for q in sorted({r["band"] for r in rows})}}
            for m,rows in groups.items()}


def report(a):
    guard(a)
    result = summary(a)
    E.write_new(a.run/f"summary-{a.role}.json",result)
    print(json.dumps({m:r["all"] for m,r in result.items()},indent=2),flush=True)
    if a.role == "confirmation":
        chosen = json.loads((a.run/"frozen.json").read_text())["method"]
        s = result[chosen]["all"]
        passed = s["delta"]["ci_low"]>-.02 and 1-s["mean_share"]>=.30 and s["n"]==2000
        E.write_new(a.run/"verdict.json",{"passed":passed,"criterion":"lower95% delta > -.02 and reduction >= .30 on all2000",
                                          "method":chosen,"result":s})


def freeze(a):
    guard(a)
    if a.role != "development": raise ValueError("freeze only on development")
    result = summary(a)
    qualified = [(r["all"]["mean_share"],-r["all"]["f1"],m) for m,r in result.items()
                 if m in POLICIES and r["all"]["delta"]["ci_low"]>-.02 and 1-r["all"]["mean_share"]>=.30]
    if not qualified:
        E.write_new(a.run/"selection-failed.json",{"reason":"No candidate passed the fixed development gates"})
        raise SystemExit("No development candidate qualifies")
    chosen = min(qualified)[2]
    E.write_new(a.run/"frozen.json",{"method":chosen,"policy":POLICIES[chosen],"sources":source_hashes(),
                                    "data_sha256":C.sha256_file(LOCK),"development":result[chosen]["all"]})
    print("Frozen",chosen,flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage",choices=("init","cpu","encode","contexts","reuse","answer","report","freeze"))
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--role",choices=("development","confirmation"),default="development")
    p.add_argument("--artifacts",type=Path)
    p.add_argument("--source-run",type=Path)
    a = p.parse_args()
    if a.stage in ("cpu","encode") and a.artifacts is None: p.error("this stage needs --artifacts")
    globals()[a.stage](a)


if __name__ == "__main__": main()
