#!/usr/bin/env python3
"""Session accumulation and abstention, gate experiment (docs/prereg_session_abstention.md).

A clinician's session is the 20 LongHealth task-1 questions about one patient, asked in a random order.

  Part A, accumulation (no model): how fast does the union of what each question sends cover the patient's record?
     Policies: BM25 cuts at 10% and 30% of the words, the gold evidence sentences alone, and the evidence sentences
     with one neighbour each side. 50 seeded orders per patient.
  Part B, abstention as a privacy gate (models): for every question, an intact record (answerable) and a variant with
     its evidence sentences, and any sentence containing the correct option's text, cut out of the original string
     (unanswerable). Six options, F = "cannot be answered". Scored by parsed letter. Batch size 1, and a fixed
     100-prompt subset is answered again to measure reproducibility.

  python scripts/sa_run.py init
  python scripts/sa_run.py answer --run-dir RUN --reader qwen2.5-7b
  python scripts/sa_run.py repro --run-dir RUN --reader qwen2.5-7b
  python scripts/sa_run.py analyze --run-dir RUN

The run stores ids and hashes only, never LongHealth text (the authors ask that examples not be shared).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import socket
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ci_run as CI  # noqa: E402
import deleg_common as D  # noqa: E402
import kd_run as K  # noqa: E402
import lh_common as L  # noqa: E402
import lhf_run as F  # noqa: E402
import menu_common as M  # noqa: E402
import menu_run as R  # noqa: E402
import selqa_common as C  # noqa: E402

# ---- Pre-registered settings (docs/prereg_session_abstention.md) ---------------------------------------
READERS = ("qwen2.5-3b", "qwen2.5-7b", "qwen2.5-32b-awq")
POLICIES = ("cut0.1", "cut0.3", "evidence", "evidence1")
SESSION_ORDERS = 50
K_REPORT = (1, 5, 10, 20)
ACCUMULATE_POLICY, ACCUMULATE_K, ACCUMULATE_SHARE = "cut0.3", 10, 0.5
TPR_MIN, FPR_MAX = 0.60, 0.10
MIN_ANSWER_CHARS = 6            # answer texts at least this long are also cut wherever they occur
REPRO_N = 100
BATCH_SIZE = 1
SEED = 20261120
OUT_ROOT = C.REPO_ROOT / "reports" / "session_abstention"
SETTINGS = {"readers": READERS, "policies": POLICIES, "session_orders": SESSION_ORDERS, "k_report": K_REPORT,
            "accumulate": [ACCUMULATE_POLICY, ACCUMULATE_K, ACCUMULATE_SHARE], "tpr_min": TPR_MIN, "fpr_max": FPR_MAX,
            "min_answer_chars": MIN_ANSWER_CHARS, "repro_n": REPRO_N, "batch_size": BATCH_SIZE, "seed": SEED,
            "answer_tokens": L.TOKENS["answer"], "cover": D.COVER}
# --------------------------------------------------------------------------------------------------------


def evidence_indices(documents: str, evidence: Sequence[str], sents) -> set:
    marked = set()
    for ev in evidence:
        start = 0
        while ev:
            i = documents.find(ev, start)
            if i < 0:
                break
            j = i + len(ev)
            marked.update(k for k, (s, e, _) in enumerate(sents) if s < j and e > i)
            start = i + 1
    return marked


def unanswerable(item: Dict) -> Tuple[str, Dict]:
    """The record with the question's evidence sentences, and any sentence containing the correct option's text
    (when that text has at least MIN_ANSWER_CHARS characters), cut out of the original string. Every other character
    is kept as it was, so whitespace and layout do not change."""
    docs = item["documents"]
    sents = C.split_sentences(docs)
    ev = evidence_indices(docs, item["evidence"], sents)
    answer = item["correct"].strip()
    qualifies = len(answer) >= MIN_ANSWER_CHARS
    by_answer = {k for k, (_, _, t) in enumerate(sents) if qualifies and answer.lower() in t.lower()}
    remove = sorted(ev | by_answer)
    pieces, last = [], 0
    for k in remove:
        s, e, _ = sents[k]
        pieces.append(docs[last:s]); last = e
    pieces.append(docs[last:])
    out = "".join(pieces)
    info = {"evidence_sentences": len(ev), "answer_sentences": len(by_answer - ev), "removed_words": len(docs.split()) - len(out.split()),
            "evidence_found": bool(ev), "answer_checked": qualifies, "leak": qualifies and answer.lower() in out.lower()}
    return out, info


def build(bench: Dict) -> List[Dict]:
    """Task-1 items in the confirmation run's order 0, with cuts, evidence contexts and unanswerable variants."""
    items = L.build_items(bench, ("T1",), L.SEED)
    for it in items:
        query = it["question"] + "\n" + it["options"]
        it["payload"] = {"cut0.1": L.bm25_cut(it["documents"], query, 0.1), "cut0.3": L.bm25_cut(it["documents"], query, 0.3),
                         "evidence": " ".join(CI.evidence_sentences(it["documents"], it["evidence"])),
                         "evidence1": K.evidence_context(it["documents"], it["evidence"], 1)[0]}
        it["options6"] = it["options"] + f"\nF: {L.CANNOT}"
        it["gold"] = K.gold_letter(it)
        it["unans"], it["unans_info"] = unanswerable(it)
    return items


def item_row(it: Dict) -> Dict:
    return {"id": it["id"], "patient_id": it["patient_id"], "no": it["no"], "gold": it["gold"],
            "doc_sha": C.sha256_text(it["documents"]), "unans_sha": C.sha256_text(it["unans"]),
            "payload_sha": {p: C.sha256_text(t) for p, t in it["payload"].items()}, "unans_info": it["unans_info"]}


def load_ident(run_dir: Path) -> Dict:
    ident = json.loads((run_dir / "manifest.json").read_text())["identity"]
    ident["run_dir"] = str(run_dir)
    return ident


def load_items(ident: Dict) -> List[Dict]:
    bench_path = Path(ident["bench_path"]) if ident["dry_run"] else L.LH_PATH
    items = build(L.load_benchmark(bench_path, check=not ident["dry_run"]))
    stored = {r["id"]: r for r in C.read_jsonl(Path(ident["run_dir"]) / "items.jsonl")}
    if len(stored) != len(items) or any(stored.get(it["id"]) != item_row(it) for it in items):
        raise SystemExit("the rebuilt items do not match what this run was initialized with")
    return items


def cmd_init(args) -> Path:
    git = R.git_state(); R.require_clean(git, args.dry_run)
    items = build(L.load_benchmark(args.bench, check=not args.dry_run))
    tag = "dryrun" if args.dry_run else "full"
    run_dir = args.out_root / f"{R.now()}-{(git['commit'] or 'nogit')[:7]}-{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    identity = {"experiment": "session-abstention-gate", "prereg": "docs/prereg_session_abstention.md", "git_commit": git["commit"],
                "dry_run": args.dry_run, "bench_path": str(args.bench.resolve()), "bench_sha256": C.sha256_file(args.bench),
                "longhealth_commit": L.LH_COMMIT, "readers": list(READERS), "settings": SETTINGS, "prompts_sha256": L.PROMPTS_SHA}
    C.write_json_new(run_dir / "manifest.json", {"identity": identity, "created_utc": R.now()})
    R.write_jsonl(run_dir / "items.jsonl", [item_row(it) for it in items])
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": "init", "utc": R.now(), "host": socket.gethostname(), "dirty_paths": git["dirty_paths"]})
    leaks = sum(it["unans_info"]["leak"] for it in items)
    missing = sum(not it["unans_info"]["evidence_found"] for it in items)
    print(f"RUN_DIR={run_dir}\n{len(items)} items; evidence not located for {missing}; answer text still present after cutting for {leaks}", flush=True)
    return run_dir


# ---- Part B stages -------------------------------------------------------------------------------------

def jobs_for(items: Sequence[Dict]) -> List[Tuple[str, List[Dict[str, str]]]]:
    jobs = []
    for it in items:
        probe = {"question": it["question"], "options": it["options6"]}
        jobs.append((f"{it['id']}|ans", L.qa_messages(it["documents"], probe)))
        jobs.append((f"{it['id']}|unans", L.qa_messages(it["unans"], probe)))
    return jobs


def repro_ids(items: Sequence[Dict]) -> List[str]:
    ids = sorted(j for it in items for j in (f"{it['id']}|ans", f"{it['id']}|unans"))
    return sorted(random.Random(SEED).sample(ids, min(REPRO_N, len(ids))))


def run_jobs(args, stage: str) -> None:
    ident = load_ident(args.run_dir)
    git = R.git_state(); R.require_clean(git, ident["dry_run"])
    if not ident["dry_run"] and git["commit"] != ident["git_commit"]:
        raise SystemExit(f"code is at {git['commit']}, but this run was initialized at {ident['git_commit']}")
    if args.reader not in ident["readers"]:
        raise SystemExit(f"--reader must be one of {ident['readers']}")
    items = load_items(ident)
    jobs = jobs_for(items)
    if stage == "repro":
        keep = set(repro_ids(items))
        jobs = [j for j in jobs if j[0] in keep]
    out_dir = args.run_dir / stage / args.reader
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "shard-0-of-1.jsonl"
    done = {r["id"] for r in C.read_jsonl(out)}
    todo = [j for j in jobs if j[0] not in done]
    engine = F.make_chat(args.reader, ident["dry_run"], args.model_path, BATCH_SIZE, args.awq_loader)
    if not (out_dir / "engine.json").exists():
        C.write_json_new(out_dir / "engine.json", {**engine.identity, "first_shard_utc": R.now(), "batch_size": BATCH_SIZE})
    C.append_jsonl(args.run_dir / "sessions.jsonl", {"stage": f"{stage} {args.reader}", "utc": R.now(), "host": socket.gethostname(),
                                                    "dirty_paths": git["dirty_paths"], "engine": engine.identity, "batch_size": BATCH_SIZE})
    print(f"{stage} [{args.reader}]: {len(jobs)} jobs, {len(done)} done, {len(todo)} to go", flush=True)
    for start in range(0, len(todo), 8):
        chunk = todo[start:start + 8]
        texts = [engine.generate([j[1]], L.TOKENS["answer"])[0] for j in chunk]      # one prompt at a time
        with open(out, "a", encoding="utf-8") as f:
            for j, t in zip(chunk, texts):
                f.write(json.dumps({"id": j[0], "text": t}, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        print(f"{stage} [{args.reader}] {len(done) + start + len(chunk)}/{len(jobs)}", flush=True)


def cmd_answer(args) -> None:
    run_jobs(args, "answers")


def cmd_repro(args) -> None:
    run_jobs(args, "repro")


# ---- analysis ------------------------------------------------------------------------------------------

def union_curves(items: Sequence[Dict], orders: int = SESSION_ORDERS) -> Dict:
    """Part A. For each patient and seeded order, the share of the record's clinical words (and sentences) covered by
    the union of what the first k questions send, under each policy."""
    by_patient: Dict[str, List[Dict]] = {}
    for it in items:
        by_patient.setdefault(it["patient_id"], []).append(it)
    rows = {p: {k: [] for k in range(1, 21)} for p in POLICIES}
    sent_rows = {p: {k: [] for k in K_REPORT} for p in POLICIES}
    crossings = {p: {0.5: [], 0.8: []} for p in POLICIES}
    for pid, its in sorted(by_patient.items()):
        its = sorted(its, key=lambda x: x["id"])
        note = D.content_words(its[0]["documents"])
        sents = [w for w in (D.content_words(t) for _, _, t in C.split_sentences(its[0]["documents"])) if w]
        words = {it["id"]: {p: D.content_words(it["payload"][p]) for p in POLICIES} for it in its}
        rng = random.Random(f"{SEED}:{pid}")
        for _ in range(orders):
            order = rng.sample(its, len(its))
            for p in POLICIES:
                union, crossed = set(), {0.5: None, 0.8: None}
                for k, it in enumerate(order, 1):
                    union |= words[it["id"]][p]
                    share = len(note & union) / len(note) if note else 0.0
                    rows[p][k].append({"patient_id": pid, "v": share})
                    for t in crossed:
                        if crossed[t] is None and share >= t:
                            crossed[t] = k
                    if k in K_REPORT:
                        covered = sum(len(s & union) / len(s) >= D.COVER for s in sents)
                        sent_rows[p][k].append({"patient_id": pid, "v": covered / len(sents) if sents else 0.0})
                for t, k in crossed.items():
                    crossings[p][t].append(k if k is not None else len(its) + 1)
    out = {}
    for p in POLICIES:
        out[p] = {"words": {}, "sentences": {}, "median_k_to": {}}
        for k in K_REPORT:
            if rows[p][k]:
                m, ci = F.cluster_mean_ci(rows[p][k], "v")
                s, sci = F.cluster_mean_ci(sent_rows[p][k], "v")
                out[p]["words"][str(k)] = {"mean": m, "ci": ci}
                out[p]["sentences"][str(k)] = {"mean": s, "ci": sci}
        out[p]["curve"] = [M.mean([x["v"] for x in rows[p][k]]) for k in range(1, 21) if rows[p][k]]
        for t, ks in crossings[p].items():
            out[p]["median_k_to"][str(t)] = statistics.median(ks) if ks else None
    return out


def accumulation_verdict(curves: Dict) -> str:
    v = curves.get(ACCUMULATE_POLICY, {}).get("words", {}).get(str(ACCUMULATE_K))
    if v is None:
        return "NOT DECIDABLE"
    return "ACCUMULATES" if v["mean"] >= ACCUMULATE_SHARE else "DOES NOT ACCUMULATE"


def abstention_verdict(tpr: float, fpr: float) -> str:
    return "USEFUL" if tpr >= TPR_MIN and fpr <= FPR_MAX else "NOT USEFUL"


def gate_decision(accumulation: str, any_useful: bool) -> str:
    if accumulation == "NOT DECIDABLE":
        return "NOT DECIDABLE"
    if accumulation != "ACCUMULATES":
        return "STOP"
    return "FULL STUDY" if any_useful else "ACCUMULATION PAPER"


def cmd_analyze(args) -> Path:
    ident = load_ident(args.run_dir)
    items = load_items(ident)
    valid = [it for it in items if it["unans_info"]["evidence_found"] and not it["unans_info"]["leak"]]
    res = {"run": args.run_dir.name, "generated_utc": R.now(), "blockers": ["dry run with stub models"] if ident["dry_run"] else [],
           "items": len(items), "probe_items": len(valid),
           "construction": {"evidence_not_found": sum(not it["unans_info"]["evidence_found"] for it in items),
                            "leaks": sum(it["unans_info"]["leak"] for it in items),
                            "mean_removed_words": M.mean([it["unans_info"]["removed_words"] for it in valid]) if valid else 0.0,
                            "answer_checked": sum(it["unans_info"]["answer_checked"] for it in items)},
           "accumulation": union_curves(items), "readers": {}}
    res["accumulation_verdict"] = accumulation_verdict(res["accumulation"])
    for r in ident["readers"]:
        got = K.read_rows(args.run_dir / "answers" / r / "shard-0-of-1.jsonl", "text")
        if not all(f"{it['id']}|{c}" in got for it in valid for c in ("ans", "unans")):
            res["blockers"].append(f"answers incomplete for {r}")
            continue
        rows = []
        for it in valid:
            a, u = L.choice(got[f"{it['id']}|ans"]), L.choice(got[f"{it['id']}|unans"])
            rows.append({"patient_id": it["patient_id"], "abstain_unans": 1.0 if u == "F" else 0.0, "abstain_ans": 1.0 if a == "F" else 0.0,
                         "correct_ans": 1.0 if a == it["gold"] else 0.0, "unparsed": (a is None) + (u is None),
                         "text_correct_ans": 1.0 if L.correct(got[f"{it['id']}|ans"], it) else 0.0})
        tpr, tci = F.cluster_mean_ci(rows, "abstain_unans")
        fpr, fci = F.cluster_mean_ci(rows, "abstain_ans")
        acc, aci = F.cluster_mean_ci(rows, "correct_ans")
        entry = {"tpr": tpr, "tpr_ci": tci, "fpr": fpr, "fpr_ci": fci, "accuracy_answerable": acc, "accuracy_ci": aci,
                 "text_accuracy_answerable": M.mean([x["text_correct_ans"] for x in rows]),
                 "unparsed_rate": sum(x["unparsed"] for x in rows) / (2 * len(rows)), "verdict": abstention_verdict(tpr, fpr)}
        rep = K.read_rows(args.run_dir / "repro" / r / "shard-0-of-1.jsonl", "text")
        ids = repro_ids(items)
        if all(i in rep for i in ids):
            entry["reproducibility"] = M.mean([1.0 if rep[i] == got.get(i) else 0.0 for i in ids])
        else:
            res["blockers"].append(f"reproducibility reruns incomplete for {r}")
        res["readers"][r] = entry
    any_useful = any(v["verdict"] == "USEFUL" for v in res["readers"].values())
    res["gate"] = {"decision": gate_decision(res["accumulation_verdict"], any_useful), "accumulation": res["accumulation_verdict"],
                   "useful_readers": [r for r, v in res["readers"].items() if v["verdict"] == "USEFUL"]}
    md = R.write_report(args.run_dir, "analysis", res, render(res))
    print(f"ANALYSIS={md}\nGATE={res['gate']['decision']}", flush=True)
    return md


def render(res: Dict) -> str:
    status = "NOT VALID: " + "; ".join(res["blockers"]) if res["blockers"] else "VALID"
    g, acc = res["gate"], res["accumulation"]
    pct = lambda v: f"{v:.1%}"
    out = [f"# Session accumulation and abstention, gate experiment: {res['run']}", "", f"**{status}**", "",
           f"**Gate: {g['decision']}** (accumulation: {g['accumulation']}; useful abstention readers: {', '.join(g['useful_readers']) or 'none'})", "",
           "## Part A: how fast a session's disclosures cover the record", "",
           f"Share of the patient's clinical words covered by the union of what the first k questions send; {SESSION_ORDERS} seeded "
           "orders per patient; 95% intervals resampling patients. Sentence share: sentences at least half of whose clinical words are covered.", "",
           "| Policy | k = 1 | k = 5 | k = 10 | k = 20 | Sentences at k = 10 | Median k to 50% | Median k to 80% |", "|---|---|---|---|---|---:|---:|---:|"]
    for p, v in acc.items():
        def cell(k, v=v):
            w = v["words"].get(str(k))           # n/a when sessions are shorter than k
            return f"{pct(w['mean'])} ({pct(w['ci'][0])} to {pct(w['ci'][1])})" if w else "n/a"
        mk = lambda t, v=v: "never" if v["median_k_to"][t] is None or v["median_k_to"][t] > 20 else f"{v['median_k_to'][t]:g}"
        s10 = v["sentences"].get("10")
        out.append(f"| {p} | {cell(1)} | {cell(5)} | {cell(10)} | {cell(20)} | {pct(s10['mean']) if s10 else 'n/a'} | {mk('0.5')} | {mk('0.8')} |")
    c = res["construction"]
    out += ["", f"Accumulation verdict ({ACCUMULATE_POLICY}, k = {ACCUMULATE_K}, threshold {ACCUMULATE_SHARE:.0%}): **{res['accumulation_verdict']}**.", "",
            "## Part B: can a reader tell that the record cannot answer?", "",
            f"{res['probe_items']} of {res['items']} questions probed (evidence not located: {c['evidence_not_found']}; answer text left after cutting: "
            f"{c['leaks']}). The unanswerable variant removes on average {c['mean_removed_words']:.0f} words. Scored by parsed letter; F = cannot be answered.", "",
            f"| Reader | Abstains when unanswerable (TPR) | Abstains when answerable (FPR) | Accuracy, answerable | Text-rule accuracy | Unparsed | Rerun exact match | Verdict (TPR >= {TPR_MIN:.0%}, FPR <= {FPR_MAX:.0%}) |",
            "|---|---|---|---|---:|---:|---:|---|"]
    for r, v in res["readers"].items():
        ci = lambda m, c: f"{pct(m)} ({pct(c[0])} to {pct(c[1])})"
        rep = pct(v["reproducibility"]) if "reproducibility" in v else "n/a"
        out.append(f"| {r} | {ci(v['tpr'], v['tpr_ci'])} | {ci(v['fpr'], v['fpr_ci'])} | {ci(v['accuracy_answerable'], v['accuracy_ci'])} | "
                   f"{pct(v['text_accuracy_answerable'])} | {pct(v['unparsed_rate'])} | {rep} | **{v['verdict']}** |")
    return "\n".join(out) + "\n"


# ---- demo and CLI --------------------------------------------------------------------------------------

def cmd_demo(args) -> Path:
    root = Path(args.out_root); root.mkdir(parents=True, exist_ok=True)
    bench = CI.tiny_bench(root / "bench.json")
    run = cmd_init(argparse.Namespace(bench=bench, dry_run=True, out_root=root / "runs"))
    for r in READERS:
        common = dict(run_dir=run, reader=r, model_path=None, awq_loader="autoawq")
        cmd_answer(argparse.Namespace(**common))
        cmd_repro(argparse.Namespace(**common))
    return cmd_analyze(argparse.Namespace(run_dir=run))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Session accumulation and abstention, gate experiment.")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--bench", type=Path, default=L.LH_PATH)
    i.add_argument("--dry-run", action="store_true")
    i.add_argument("--out-root", type=Path, default=OUT_ROOT)
    for name in ("answer", "repro"):
        s = sub.add_parser(name)
        s.add_argument("--run-dir", type=Path, required=True)
        s.add_argument("--reader", required=True, choices=F.all_readers())
        s.add_argument("--model-path")
        s.add_argument("--awq-loader", choices=M.AWQ_LOADERS, default="autoawq")
    z = sub.add_parser("analyze"); z.add_argument("--run-dir", type=Path, required=True)
    d = sub.add_parser("demo"); d.add_argument("--out-root", default="/tmp/sa_demo")
    args = p.parse_args(argv)
    {"init": cmd_init, "answer": cmd_answer, "repro": cmd_repro, "analyze": cmd_analyze, "demo": cmd_demo}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
