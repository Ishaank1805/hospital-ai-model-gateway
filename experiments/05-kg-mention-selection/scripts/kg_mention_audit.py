"""Recompute saved QA scores, tokenizer counts, source fidelity and all summary fields."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"scripts"))
import kg_eval as E
C=E.C


def check_matrix(contexts,answers,expected):
    for label,rows in (("contexts",contexts),("answers",answers)):
        pairs=[(r["patient_id"],r["method"]) for r in rows]
        if len(pairs)!=len(set(pairs)) or set(pairs)!=expected:
            raise ValueError(f"incomplete, unexpected or duplicate {label}")


def close_tree(actual,expected,errors):
    if isinstance(actual,dict):
        if set(actual)!=set(expected):raise ValueError("summary fields differ")
        for key in actual:close_tree(actual[key],expected[key],errors)
    elif isinstance(actual,float):
        errors.append(abs(actual-expected))
        if not math.isclose(actual,expected,rel_tol=0,abs_tol=1e-12):
            raise ValueError(f"summary metric mismatch: {actual} vs {expected}")
    elif actual!=expected:raise ValueError("summary value mismatch")


def audit(a):
    from transformers import AutoTokenizer
    lock=json.loads((ROOT/"data/kg_mention.lock.json").read_text())
    meta=lock["sets"][a.role];path=ROOT/meta["path"]
    if C.sha256_file(path)!=meta["sha256"]:raise ValueError("dataset hash mismatch")
    records=E.read(path);data={r["patient_id"]:r for r in records}
    if len(records)!=len(data) or len(records)!=meta["patients"]:raise ValueError("bad dataset coverage")
    manifest=json.loads((a.run/"manifest.json").read_text())
    if manifest["data"]!=lock:raise ValueError("run dataset differs")
    for name,digest in manifest["sources"].items():
        if C.sha256_file(a.run/"source"/name)!=digest:raise ValueError(f"prediction snapshot changed: {name}")
    if a.role=="confirmation":
        frozen=json.loads((a.run/"frozen.json").read_text());chosen=frozen["method"]
        if frozen["sources"]!=manifest["sources"]:raise ValueError("freeze sources differ")
        if frozen["data_sha256"]!=C.sha256_file(ROOT/"data/kg_mention.lock.json"):
            raise ValueError("frozen cohort lock changed")
        before=json.loads((a.run/"answer-inputs-development.json").read_text())
        after=json.loads((a.run/"answer-inputs-confirmation.json").read_text())
        if any(before[key]!=after[key] for key in ("reader","batch_size","max_new_tokens")):
            raise ValueError("reader stack changed between development and confirmation")
        methods={"full_note",chosen,"no_graph","lexical_only","random_matched","lead_matched"}
    else:methods={"full_note","pubmedbert_0.5",*manifest["policies"]}
    contexts=E.read(a.run/f"contexts-{a.role}.jsonl");answers=E.read(a.run/f"answers-{a.role}.jsonl")
    check_matrix(contexts,answers,{(pid,m) for pid in data for m in methods})
    pins=manifest["models"]["reader"]
    tokenizer=AutoTokenizer.from_pretrained(pins["model"],revision=pins["revision"])
    count=lambda t:len(tokenizer.encode(t,add_special_tokens=False))
    note_tokens={pid:count(r["note"]) for pid,r in data.items()}
    scored={};metric_checks=0;source_checks=0
    for r in answers:
        values=C.score_answer(r["answer"],data[r["patient_id"]]["answer"])
        for key,expected in r["metrics"].items():
            if values[key]!=expected:raise ValueError(f"raw answer score differs: {key}; check scoring dependencies")
            metric_checks+=1
        scored[r["patient_id"],r["method"]]=values
    groups=defaultdict(list)
    for r in contexts:
        source=data[r["patient_id"]]
        if r["question"]!=source["question"] or r["gold"]!=source["answer"] or r["qtype"]!=source["qtype"] or r["band"]!=source.get("band","development"):
            raise ValueError("context question/reference/type changed")
        if r["context_tokens"]!=count(r["context"]) or r["note_tokens"]!=note_tokens[r["patient_id"]]:
            raise ValueError("token counts differ")
        if r["method"]=="full_note" and r["context"]!=source["note"]:raise ValueError("full note changed")
        if "spans" in r:
            spans=r["spans"]
            if spans!=sorted(spans) or any(not 0<=s<e<=len(source["note"]) for s,e in spans):
                raise ValueError("invalid selected offsets")
            if r["context"]!="\n".join(source["note"][s:e] for s,e in spans):raise ValueError("source fidelity failed")
            source_checks+=1
        own=scored[r["patient_id"],r["method"]]
        delta=own["squad_f1"]-scored[r["patient_id"],"full_note"]["squad_f1"]
        groups[r["method"]].append({**r,"metrics":own,"delta":delta})
    def stats(rows):
        return {"n":len(rows),"f1":sum(r["metrics"]["squad_f1"] for r in rows)/len(rows),
                "mean_share":sum(r["context_tokens"]/max(1,r["note_tokens"]) for r in rows)/len(rows),
                "delta":C.paired_bootstrap([r["delta"] for r in rows],[r["band"]+":"+r["qtype"] for r in rows],2000,E.SEED),
                "large_degradation_rate":sum(r["delta"]<-.25 for r in rows)/len(rows),
                "fallbacks":sum(bool(r.get("fallback")) for r in rows),
                "budget_overflows":sum(r.get("over_budget",False) for r in rows),
                "metrics":{m:sum(r["metrics"][m] for r in rows)/len(rows) for m in rows[0]["metrics"]
                           if all(r["metrics"][m] is not None for r in rows)}}
    recomputed={m:{"all":stats(rows),"by_type":{q:stats([r for r in rows if r["qtype"]==q]) for q in sorted({r["qtype"] for r in rows})},
                    "by_band":{q:stats([r for r in rows if r["band"]==q]) for q in sorted({r["band"] for r in rows})}}
                for m,rows in groups.items()}
    errors=[]
    close_tree(recomputed,json.loads((a.run/f"summary-{a.role}.json").read_text()),errors)
    outcome={"patients":len(records),"predictions":len(answers),"metric_values_recomputed":metric_checks,
             "selector_source_span_checks":source_checks,"all_token_counts_recomputed":True,
             "all_summary_fields_recomputed":True,"maximum_summary_absolute_error":max(errors,default=0),
             "current_prediction_sources_match_snapshot":all(C.sha256_file(ROOT/name)==digest for name,digest in manifest["sources"].items()),
             "data_sha256":meta["sha256"],"input_hashes":{name:C.sha256_file(a.run/name) for name in
                 (f"contexts-{a.role}.jsonl",f"answers-{a.role}.jsonl",f"summary-{a.role}.json")}}
    if a.role=="confirmation":
        s=recomputed[chosen]["all"]
        passed=s["n"]==2000 and s["delta"]["ci_low"]>-.02 and 1-s["mean_share"]>=.30
        if passed!=json.loads((a.run/"verdict.json").read_text())["passed"]:raise ValueError("verdict differs")
        outcome["independent_verdict_passed"]=passed
        patients=list(data)
        outcome["paired_comparisons"]={m:C.paired_bootstrap(
            [scored[pid,chosen]["squad_f1"]-scored[pid,m]["squad_f1"] for pid in patients],
            [data[pid]["band"]+":"+data[pid]["qtype"] for pid in patients],2000,E.SEED)
            for m in sorted(methods-{chosen})}
    with (a.run/f"independent-audit-{a.role}.json").open("x") as f:json.dump(outcome,f,indent=2)
    print(json.dumps(outcome,indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",required=True,type=Path)
    p.add_argument("--role",required=True,choices=("development","confirmation"))
    audit(p.parse_args())


if __name__=="__main__":main()
