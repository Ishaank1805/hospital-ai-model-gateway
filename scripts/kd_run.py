#!/usr/bin/env python3
"""Knowledge dependence, first experiment (docs/prereg_knowledge_dependence.md): does the capability tax survive a
ceiling-free measure, and does closed-book answerability or evidence completeness explain it?

It builds on a finished LongHealth confirmation run (scripts/lhf_run.py), whose items and answers it reads and
never changes. New conditions, all on LongHealth task 1 with the benchmark's prompt and scoring:

  closed     the question and options with no documents          (all readers of the confirmation run)
  evidence   the gold evidence sentences plus one neighbour each side, in document order   (five readers)
  scores     option log-probabilities after "The correct answer is" for closed, evidence, the 30% cut and the
             whole record                                        (the same five readers)

  init      Link to the confirmation run, check its items by hash, build the evidence contexts, freeze settings.
            Stores ids and hashes only, never LongHealth text.
  answer    One reader, one condition (closed or evidence), resumable.
  score     One reader, all four scoring conditions, resumable (forward passes only).
  analyze   Flip rates, the power check, moderation by closed-book answerability, evidence-only loss, log-probability
            deltas, and the pre-registered Gate 1 decision.
  demo      Everything on the confirmation runner's tiny invented benchmark with stub models.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import socket
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lh_common as L  # noqa: E402
import lhf_run as F  # noqa: E402
import menu_common as M  # noqa: E402
import menu_run as R  # noqa: E402
import selqa_common as C  # noqa: E402

# ---- Pre-registered settings (docs/prereg_knowledge_dependence.md) -------------------------------------
SCORE_READERS = ("qwen2.5-7b", "qwen2.5-14b-awq", "qwen2.5-32b-awq", "llama3.1-8b", "gemma3-12b")
SCORE_CONDITIONS = ("closed", "evidence", "0.3", "whole")
ANSWER_CONDITIONS = ("closed", "evidence")
EVIDENCE_NEIGHBOURS = 1
ANSWER_PREFIX = "The correct answer is"
LETTERS = "ABCDE"
POWER_MIN = 60                  # closed-book-correct items the largest Qwen reader needs for the moderation test
GATE_EVIDENCE_READER = "qwen2.5-32b-awq"
OUT_ROOT = C.REPO_ROOT / "reports" / "knowledge_dependence"
SETTINGS = {"score_readers": SCORE_READERS, "score_conditions": SCORE_CONDITIONS, "evidence_neighbours": EVIDENCE_NEIGHBOURS,
            "answer_prefix": ANSWER_PREFIX, "letters": LETTERS, "power_min": POWER_MIN, "primary_budgets": F.PRIMARY_BUDGETS,
            "primary_family": F.PRIMARY_FAMILY, "resamples": F.RESAMPLES, "seed": L.SEED}
# --------------------------------------------------------------------------------------------------------


# ---- contexts ------------------------------------------------------------------------------------------

def evidence_context(documents: str, evidence: Sequence[str], neighbours: int = EVIDENCE_NEIGHBOURS) -> Tuple[str, bool]:
    """The sentences that overlap any gold evidence span, plus `neighbours` sentences each side, in document order.
    Returns (context, found); found is False when no evidence span occurs in the documents."""
    sents = C.split_sentences(documents)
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
    keep = sorted({m for k in marked for m in range(k - neighbours, k + neighbours + 1) if 0 <= m < len(sents)})
    return " ".join(sents[k][2] for k in keep), bool(marked)


def context_for(item: Dict, cond: str) -> str:
    if cond == "closed":
        return ""
    if cond == "evidence":
        return item["evidence_context"]
    if cond == "whole":
        return item["documents"]
    return item["cuts"][cond]


# ---- items and run identity ----------------------------------------------------------------------------

def frontier_items(frontier_dir: Path) -> Tuple[Dict, List[Dict]]:
    """The confirmation run's identity and its order-0 items, rebuilt and checked against its stored hashes."""
    fid = F.load_ident(frontier_dir)
    items = F.load_items(fid)[0]
    for it in items:
        it["evidence_context"], it["evidence_found"] = evidence_context(it["documents"], it["evidence"])
    return fid, items


def load_ident(run_dir: Path) -> Dict:
    ident = json.loads((run_dir / "manifest.json").read_text())["identity"]
    ident["run_dir"] = str(run_dir)
    return ident


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else C.REPO_ROOT / p


def load_items(ident: Dict) -> Tuple[Dict, List[Dict]]:
    fid, items = frontier_items(resolve(ident["frontier_run"]))
    stored = {r["id"]: r for r in C.read_jsonl(Path(ident["run_dir"]) / "items.jsonl")}
    if len(stored) != len(items):
        raise SystemExit("the rebuilt items differ in number from the stored ones")
    for it in items:
        s = stored.get(it["id"])
        if not s or s["doc_sha"] != C.sha256_text(it["documents"]) or s["evidence_sha"] != C.sha256_text(it["evidence_context"]):
            raise SystemExit(f"item {it['id']} does not match what this run was initialized with")
    return fid, items


def cmd_init(args) -> Path:
    git = R.git_state(); R.require_clean(git, args.dry_run)
    frontier_dir = args.frontier_run.resolve()
    fid, items = frontier_items(frontier_dir)
    if fid["dry_run"] != args.dry_run:
        raise SystemExit("a real run needs a real confirmation run, and a dry run a dry one")
    score_readers = [r for r in SCORE_READERS if r in fid["readers"]]
    tag = "dryrun" if args.dry_run else "full"
    run_dir = args.out_root / f"{R.now()}-{(git['commit'] or 'nogit')[:7]}-{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    rows = [{"id": it["id"], "patient_id": it["patient_id"], "no": it["no"], "doc_sha": C.sha256_text(it["documents"]),
             "evidence_sha": C.sha256_text(it["evidence_context"]), "evidence_found": it["evidence_found"],
             "evidence_words": len(it["evidence_context"].split()), "document_words": len(it["documents"].split())} for it in items]
    rel = str(frontier_dir.relative_to(C.REPO_ROOT)) if C.REPO_ROOT in frontier_dir.parents else str(frontier_dir)
    identity = {"experiment": "knowledge-dependence-gate1", "prereg": "docs/prereg_knowledge_dependence.md", "git_commit": git["commit"],
                "dry_run": args.dry_run, "frontier_run": rel, "frontier_manifest_sha256": C.sha256_file(frontier_dir / "manifest.json"),
                "readers": list(fid["readers"]), "score_readers": score_readers, "settings": SETTINGS,
                "prompts_sha256": L.PROMPTS_SHA}
    C.write_json_new(run_dir / "manifest.json", {"identity": identity, "created_utc": R.now()})
    R.write_jsonl(run_dir / "items.jsonl", rows)
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": "init", "utc": R.now(), "host": socket.gethostname(), "dirty_paths": git["dirty_paths"]})
    found = sum(r["evidence_found"] for r in rows)
    print(f"RUN_DIR={run_dir}\n{len(rows)} items; evidence located for {found}; score readers: {', '.join(score_readers)}", flush=True)
    return run_dir


# ---- engines -------------------------------------------------------------------------------------------

def letter_logprobs(engine, batch: Sequence[List[Dict[str, str]]], batch_size: int) -> List[Dict[str, float]]:
    """Log-probability of each option letter as the next token after the answer prefix, renormalized over the letters."""
    if engine.identity.get("engine") == "stub":
        out = []
        for msgs in batch:
            h = hashlib.sha256((engine.identity["reader"] + msgs[-1]["content"]).encode()).digest()
            raw = {l: -1.0 - (h[i] / 64.0) for i, l in enumerate(LETTERS)}
            out.append(normalize(raw))
        return out
    inner = engine.inner
    tok, model, torch = inner.tok, inner.model, inner.torch
    ids = {l: tok.encode(" " + l, add_special_tokens=False)[-1] for l in LETTERS}
    out = []
    for start in range(0, len(batch), batch_size):
        chunk = batch[start:start + batch_size]
        texts = [tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True) + ANSWER_PREFIX for m in chunk]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            try:
                logits = model(**enc, logits_to_keep=1).logits[:, -1, :]
            except TypeError:
                logits = model(**enc).logits[:, -1, :]
        logp = torch.log_softmax(logits.float(), dim=-1)
        for row in logp:
            out.append(normalize({l: float(row[ids[l]]) for l in LETTERS}))
    return out


def normalize(raw: Dict[str, float]) -> Dict[str, float]:
    top = max(raw.values())
    z = top + math.log(sum(math.exp(v - top) for v in raw.values()))
    return {l: v - z for l, v in raw.items()}


def gold_letter(item: Dict) -> str:
    opts = re.findall(r"(?:\n|^)([A-F]): (.*?)(?=(?:\n[A-F]: )|\Z)", item["options"], re.DOTALL)
    for letter, text in opts:
        if text == item["correct"]:
            return letter
    raise SystemExit(f"no option matches the answer for {item['id']}")


# ---- stages --------------------------------------------------------------------------------------------

def check_stage(args, ident: Dict, readers: Sequence[str]) -> Dict:
    git = R.git_state(); R.require_clean(git, ident["dry_run"])
    if not ident["dry_run"] and git["commit"] != ident["git_commit"]:
        raise SystemExit(f"code is at {git['commit']}, but this run was initialized at {ident['git_commit']}")
    if args.reader not in readers:
        raise SystemExit(f"--reader must be one of {list(readers)}")
    return git


def write_rows(path: Path, rows: Sequence[Dict]) -> None:
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush(); os.fsync(f.fileno())


def cmd_answer(args) -> None:
    ident = load_ident(args.run_dir)
    readers = ident["readers"] if args.condition == "closed" else ident["score_readers"]
    git = check_stage(args, ident, readers)
    _, items = load_items(ident)
    jobs = [(f"{it['id']}|{args.condition}", L.qa_messages(context_for(it, args.condition), it)) for it in items]
    out_dir = args.run_dir / "answers" / args.reader / args.condition
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "shard-0-of-1.jsonl"
    done = {r["id"] for r in C.read_jsonl(out)}
    todo = sorted((j for j in jobs if j[0] not in done), key=lambda j: sum(len(m["content"]) for m in j[1]))
    engine = F.make_chat(args.reader, ident["dry_run"], args.model_path, args.batch_size, args.awq_loader)
    if not (out_dir / "engine.json").exists():
        C.write_json_new(out_dir / "engine.json", {**engine.identity, "first_shard_utc": R.now()})
    C.append_jsonl(args.run_dir / "sessions.jsonl", {"stage": f"answer {args.reader} {args.condition}", "utc": R.now(), "host": socket.gethostname(),
                                                    "dirty_paths": git["dirty_paths"], "engine": engine.identity, "batch_size": args.batch_size})
    print(f"answer [{args.reader}] {args.condition}: {len(jobs)} jobs, {len(done)} done, {len(todo)} to go", flush=True)
    step = max(1, args.batch_size * 8)
    for start in range(0, len(todo), step):
        chunk = todo[start:start + step]
        texts = engine.generate([j[1] for j in chunk], L.TOKENS["answer"])
        write_rows(out, [{"id": j[0], "text": t} for j, t in zip(chunk, texts)])
        print(f"answer [{args.reader}] {args.condition} {len(done) + start + len(chunk)}/{len(jobs)}", flush=True)


def cmd_score(args) -> None:
    ident = load_ident(args.run_dir)
    git = check_stage(args, ident, ident["score_readers"])
    _, items = load_items(ident)
    jobs = [(f"{it['id']}|{c}", L.qa_messages(context_for(it, c), it)) for it in items for c in SCORE_CONDITIONS]
    out_dir = args.run_dir / "scores" / args.reader
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "shard-0-of-1.jsonl"
    done = {r["id"] for r in C.read_jsonl(out)}
    todo = sorted((j for j in jobs if j[0] not in done), key=lambda j: sum(len(m["content"]) for m in j[1]))
    engine = F.make_chat(args.reader, ident["dry_run"], args.model_path, args.batch_size, args.awq_loader)
    if not (out_dir / "engine.json").exists():
        C.write_json_new(out_dir / "engine.json", {**engine.identity, "first_shard_utc": R.now(), "answer_prefix": ANSWER_PREFIX})
    C.append_jsonl(args.run_dir / "sessions.jsonl", {"stage": f"score {args.reader}", "utc": R.now(), "host": socket.gethostname(),
                                                    "dirty_paths": git["dirty_paths"], "engine": engine.identity, "batch_size": args.batch_size})
    print(f"score [{args.reader}]: {len(jobs)} jobs, {len(done)} done, {len(todo)} to go", flush=True)
    step = max(1, args.batch_size * 8)
    for start in range(0, len(todo), step):
        chunk = todo[start:start + step]
        scores = letter_logprobs(engine, [j[1] for j in chunk], args.batch_size)
        write_rows(out, [{"id": j[0], "logp": s} for j, s in zip(chunk, scores)])
        print(f"score [{args.reader}] {len(done) + start + len(chunk)}/{len(jobs)}", flush=True)


def read_rows(path: Path, field: str) -> Dict[str, object]:
    got: Dict[str, object] = {}
    for r in C.read_jsonl(path):
        if r["id"] in got and got[r["id"]] != r[field]:
            raise SystemExit(f"two different values for {r['id']} in {path}")
        got[r["id"]] = r[field]
    return got


# ---- analysis ------------------------------------------------------------------------------------------

def slope(rows: List[Dict], design, index: int) -> Dict:
    fit = M.cluster_bootstrap_ols(rows, design, index, resamples=F.RESAMPLES)
    return {"estimate": fit["estimate"], "ci": [fit["ci_low"], fit["ci_high"]], "n_rows": fit["n_rows"], "n_clusters": fit["n_clusters"]}


def three_way(fit: Dict) -> str:
    if fit["ci"][0] > 0:
        return "HOLDS"
    return "INCONCLUSIVE" if fit["estimate"] > 0 else "FAILS"


def gate_decision(flip_verdict: Optional[str], moderation_verdict: Optional[str], evidence_verdict: Optional[str]) -> Tuple[str, bool]:
    """Gate 1 (docs/prereg_knowledge_dependence.md): CONTINUE needs the flip-rate tax to hold AND a moderator signal,
    meaning a negative, adequately powered interaction or an evidence-only loss above zero for the 32B reader."""
    moderator = moderation_verdict == "NEGATIVE" or evidence_verdict == "ABOVE ZERO"
    if flip_verdict is None:
        return "NOT DECIDABLE", moderator
    if flip_verdict == "FAILS":
        return "ABANDON", moderator
    if flip_verdict == "HOLDS" and moderator:
        return "CONTINUE", moderator
    return "PILOT", moderator


def cmd_analyze(args) -> Path:
    ident = load_ident(args.run_dir)
    fid, items = load_items(ident)
    fdir = resolve(ident["frontier_run"])
    run_dir = args.run_dir
    res = {"run": run_dir.name, "generated_utc": R.now(), "blockers": ["dry run with stub models"] if ident["dry_run"] else [],
           "frontier_run": ident["frontier_run"], "flip": {}, "gain": {}, "closed": {}, "power": {}, "moderation": {},
           "evidence": {}, "logprob": {}, "evidence_coverage": {}}
    found = [it for it in items if it["evidence_found"]]
    res["evidence_coverage"] = {"items": len(items), "found": len(found),
                                "mean_share_of_words": M.mean([len(it["evidence_context"].split()) / max(1, len(it["documents"].split())) for it in found])}

    # A. flip and gain rates from the confirmation run's answers (no new runs)
    acc: Dict[str, Dict[str, Dict[str, float]]] = {}
    for r in fid["readers"]:
        ans = F.read_answers(fdir, r)
        need = [F.job_id(it, c) for it in items for c in F.conditions(r, 0)]
        if not all(j in ans for j in need):
            res["blockers"].append(f"confirmation answers incomplete for {r}")
            continue
        acc[r] = {it["id"]: {c: 1.0 if L.correct(ans[F.job_id(it, c)], it) else 0.0 for c in F.conditions(r, 0)} for it in items}
    for fam, members in F.FAMILIES.items():
        present = [r for r in members if r in acc]
        if len(present) < 2:
            continue
        sizes = {r: math.log2(F.params_b(r)) for r in present}
        c0 = sum(sizes.values()) / len(sizes)
        flips, gains = [], []
        for r in present:
            for it in items:
                a = acc[r][it["id"]]
                share_wrong = M.mean([1.0 - a[f"{b:g}"] for b in F.PRIMARY_BUDGETS])
                share_right = M.mean([a[f"{b:g}"] for b in F.PRIMARY_BUDGETS])
                row = {"patient_id": it["patient_id"], "c": sizes[r] - c0, "reader": r, "id": it["id"]}
                (flips if a["whole"] == 1.0 else gains).append({**row, "loss": share_wrong if a["whole"] == 1.0 else share_right})
        fit = slope(flips, lambda z: [1.0, z["c"]], 1)
        res["flip"][fam] = {**fit, "verdict": three_way(fit), "primary": fam == F.PRIMARY_FAMILY,
                            "by_reader": {r: M.mean([x["loss"] for x in flips if x["reader"] == r]) for r in present}}
        if gains:
            res["gain"][fam] = {**slope(gains, lambda z: [1.0, z["c"]], 1),
                                "by_reader": {r: M.mean([x["loss"] for x in gains if x["reader"] == r]) for r in present}}

    # B. closed-book accuracy for every reader, and the power check
    closed: Dict[str, Dict[str, float]] = {}
    for r in ident["readers"]:
        got = read_rows(run_dir / "answers" / r / "closed" / "shard-0-of-1.jsonl", "text")
        if not all(f"{it['id']}|closed" in got for it in items):
            res["blockers"].append(f"closed-book answers incomplete for {r}")
            continue
        closed[r] = {it["id"]: 1.0 if L.correct(got[f"{it['id']}|closed"], it) else 0.0 for it in items}
        res["closed"][r] = {"accuracy": M.mean(list(closed[r].values())), "correct_items": int(sum(closed[r].values()))}
    qwen = [r for r in F.FAMILIES[F.PRIMARY_FAMILY] if r in acc and r in closed]
    largest = max(qwen, key=F.params_b) if qwen else None
    n_answerable = int(sum(closed[largest].values())) if largest else 0
    res["power"] = {"reader": largest, "closed_correct_items": n_answerable, "minimum": POWER_MIN, "ok": n_answerable >= POWER_MIN}

    # C. moderation of the flip slope by closed-book answerability (primary family)
    if len(qwen) >= 2:
        sizes = {r: math.log2(F.params_b(r)) for r in qwen}
        c0 = sum(sizes.values()) / len(sizes)
        rows = []
        for r in qwen:
            for it in items:
                a = acc[r][it["id"]]
                if a["whole"] != 1.0:
                    continue
                rows.append({"patient_id": it["patient_id"], "c": sizes[r] - c0, "k": closed[r][it["id"]],
                             "loss": M.mean([1.0 - a[f"{b:g}"] for b in F.PRIMARY_BUDGETS])})
        fit = slope(rows, lambda z: [1.0, z["c"], z["k"], z["c"] * z["k"]], 3)
        verdict = "NEGATIVE" if fit["ci"][1] < 0 else ("POSITIVE" if fit["ci"][0] > 0 else "NOT SHOWN")
        res["moderation"] = {**fit, "verdict": verdict if res["power"]["ok"] else "UNDERPOWERED",
                             "verdict_if_powered": verdict, "share_closed_answerable": M.mean([x["k"] for x in rows])}

    # D. evidence-only loss: whole-record accuracy (confirmation run) minus evidence-only accuracy (this run)
    for r in ident["score_readers"]:
        got = read_rows(run_dir / "answers" / r / "evidence" / "shard-0-of-1.jsonl", "text")
        if r not in acc or not all(f"{it['id']}|evidence" in got for it in found):
            res["blockers"].append(f"evidence-only answers incomplete for {r}")
            continue
        rows = [{"patient_id": it["patient_id"], "d": acc[r][it["id"]]["whole"] - (1.0 if L.correct(got[f"{it['id']}|evidence"], it) else 0.0)}
                for it in found]
        m, ci = F.cluster_mean_ci(rows, "d")
        res["evidence"][r] = {"loss": m, "ci": ci, "verdict": "ABOVE ZERO" if ci[0] > 0 else ("BELOW ZERO" if ci[1] < 0 else "NOT SHOWN")}

    # E. option log-probabilities: mean log-probability of the gold letter by condition, and deltas from the whole record
    for r in ident["score_readers"]:
        got = read_rows(run_dir / "scores" / r / "shard-0-of-1.jsonl", "logp")
        if not all(f"{it['id']}|{c}" in got for it in items for c in SCORE_CONDITIONS):
            res["blockers"].append(f"scores incomplete for {r}")
            continue
        gold = {it["id"]: gold_letter(it) for it in items}
        lp = {c: {it["id"]: got[f"{it['id']}|{c}"][gold[it["id"]]] for it in items} for c in SCORE_CONDITIONS}
        entry = {"mean_gold_logp": {c: M.mean(list(lp[c].values())) for c in SCORE_CONDITIONS}}
        for c in ("closed", "evidence", "0.3"):
            rows = [{"patient_id": it["patient_id"], "d": lp[c][it["id"]] - lp["whole"][it["id"]]} for it in items
                    if c != "evidence" or it["evidence_found"]]
            m, ci = F.cluster_mean_ci(rows, "d")
            entry[f"delta_{c}"] = {"mean": m, "ci": ci}
        res["logprob"][r] = entry

    # Gate 1, as pre-registered
    flip = res["flip"].get(F.PRIMARY_FAMILY)
    ev = res["evidence"].get(GATE_EVIDENCE_READER)
    gate, moderator = gate_decision(flip["verdict"] if flip else None, res["moderation"].get("verdict"), ev["verdict"] if ev else None)
    res["gate1"] = {"decision": gate, "flip_verdict": flip["verdict"] if flip else None, "moderator_signal": moderator}
    md = R.write_report(run_dir, "analysis", res, render(res))
    print(f"ANALYSIS={md}\nGATE1={gate}", flush=True)
    return md


def render(res: Dict) -> str:
    f = R.fmt
    ci = lambda v: f"{f(v['estimate'], 3, True)} ({f(v['ci'][0], 3, True)} to {f(v['ci'][1], 3, True)})"
    status = "NOT VALID: " + "; ".join(res["blockers"]) if res["blockers"] else "VALID"
    g = res["gate1"]
    out = [f"# Knowledge dependence, first experiment: {res['run']}", "", f"**{status}**", "",
           f"**Gate 1: {g['decision']}** (flip-rate verdict {g['flip_verdict']}; moderator signal {'yes' if g['moderator_signal'] else 'no'})", "",
           "## A. Flip rates (ceiling-free capability tax)", "",
           "Among items a reader answers correctly with the whole record, the share of the 10, 20, 30 and 50% cuts it gets wrong; "
           "slope per doubling of size, 95% interval resampling patients. Gain rate: among items it gets wrong, the share of cuts it gets right.", "",
           "| Family | Flip-rate slope | Verdict | Flip rate by reader | Gain-rate slope |", "|---|---|---|---|---|"]
    for fam, v in res["flip"].items():
        tag = " (primary)" if v["primary"] else ""
        by = ", ".join(f"{r} {x:.2f}" for r, x in v["by_reader"].items())
        gain = ci(res["gain"][fam]) if fam in res["gain"] else ""
        out.append(f"| {fam}{tag} | {ci(v)} | **{v['verdict']}** | {by} | {gain} |")
    out += ["", "## B. Closed-book accuracy and the power check", "", "| Reader | Closed-book accuracy | Items correct |", "|---|---:|---:|"]
    for r, v in res["closed"].items():
        out.append(f"| {r} | {v['accuracy']:.3f} | {v['correct_items']} |")
    p = res["power"]
    out += ["", f"Power check: {p['reader']} answers {p['closed_correct_items']} items correctly without the record (minimum {p['minimum']}): "
                f"**{'OK' if p['ok'] else 'UNDERPOWERED, so moderation moves to the HotpotQA pilot'}**.", ""]
    if res["moderation"]:
        m = res["moderation"]
        out += ["## C. Moderation by closed-book answerability (primary family)", "",
                f"Interaction of size and closed-book correctness on the flip rate: {ci(m)}; **{m['verdict']}** "
                f"({m['share_closed_answerable']:.0%} of rows answerable without the record).", ""]
    out += ["## D. Evidence-only loss", "", f"Evidence located for {res['evidence_coverage']['found']} of {res['evidence_coverage']['items']} items; "
            f"evidence contexts average {res['evidence_coverage']['mean_share_of_words']:.0%} of the record's words.", "",
            "| Reader | Whole minus evidence-only accuracy (95% CI) | Verdict |", "|---|---|---|"]
    for r, v in res["evidence"].items():
        out.append(f"| {r} | {f(v['loss'], 3, True)} ({f(v['ci'][0], 3, True)} to {f(v['ci'][1], 3, True)}) | {v['verdict']} |")
    out += ["", "## E. Gold-option log-probability (descriptive)", "",
            "| Reader | Closed | Evidence | 30% cut | Whole | Closed − whole | Evidence − whole | 30% − whole |", "|---|---:|---:|---:|---:|---|---|---|"]
    for r, v in res["logprob"].items():
        mg = v["mean_gold_logp"]
        d = lambda k: f"{f(v[k]['mean'], 2, True)} ({f(v[k]['ci'][0], 2, True)} to {f(v[k]['ci'][1], 2, True)})"
        out.append(f"| {r} | {mg['closed']:.2f} | {mg['evidence']:.2f} | {mg['0.3']:.2f} | {mg['whole']:.2f} | {d('delta_closed')} | {d('delta_evidence')} | {d('delta_0.3')} |")
    return "\n".join(out) + "\n"


# ---- demo and CLI --------------------------------------------------------------------------------------

def cmd_demo(args) -> Path:
    root = Path(args.out_root); root.mkdir(parents=True, exist_ok=True)
    fmd = F.cmd_demo(argparse.Namespace(out_root=str(root / "frontier")))
    run_dir = cmd_init(argparse.Namespace(frontier_run=fmd.parent, dry_run=True, out_root=root / "runs"))
    ident = load_ident(run_dir)
    common = dict(run_dir=run_dir, model_path=None, batch_size=4, awq_loader="autoawq")
    for r in ident["readers"]:
        cmd_answer(argparse.Namespace(reader=r, condition="closed", **common))
    for r in ident["score_readers"]:
        cmd_answer(argparse.Namespace(reader=r, condition="evidence", **common))
        cmd_score(argparse.Namespace(reader=r, **common))
    return cmd_analyze(argparse.Namespace(run_dir=run_dir))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Knowledge dependence, first experiment.")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--frontier-run", type=Path, required=True)
    i.add_argument("--dry-run", action="store_true")
    i.add_argument("--out-root", type=Path, default=OUT_ROOT)
    for name in ("answer", "score"):
        s = sub.add_parser(name)
        s.add_argument("--run-dir", type=Path, required=True)
        s.add_argument("--reader", required=True, choices=F.all_readers())
        if name == "answer":
            s.add_argument("--condition", required=True, choices=ANSWER_CONDITIONS)
        s.add_argument("--model-path")
        s.add_argument("--batch-size", type=int, default=2)
        s.add_argument("--awq-loader", choices=M.AWQ_LOADERS, default="autoawq")
    a = sub.add_parser("analyze"); a.add_argument("--run-dir", type=Path, required=True)
    d = sub.add_parser("demo"); d.add_argument("--out-root", default="/tmp/kd_demo")
    args = p.parse_args(argv)
    {"init": cmd_init, "answer": cmd_answer, "score": cmd_score, "analyze": cmd_analyze, "demo": cmd_demo}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
