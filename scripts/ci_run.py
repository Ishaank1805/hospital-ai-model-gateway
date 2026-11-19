#!/usr/bin/env python3
"""Collateral inference, gate experiment (docs/prereg_collateral_inference.md): does a cut made to answer one
question let a reader infer the answers to other questions about the same patient, whose evidence was left out,
and does that grow with the reader's capability?

It builds on two finished runs, which it reads and never changes: the LongHealth confirmation run (scripts/lhf_run.py:
items, 30% cuts, whole-record answers) and the knowledge-dependence run (scripts/kd_run.py: closed-book answers).

  pairs     For each task-1 question i and other questions j of the same patient whose gold evidence sentences are
            all absent from i's 30% cut, up to five j per i (seeded). Each pair also gets a placebo: the 30% cut of
            a question about a different patient (seeded).
  answer    One reader answers question j twice per pair: with i's cut (real) and with the placebo cut. Resumable.
  analyze   Recovery is counted only on targets the reader answers correctly with the whole record and wrongly
            closed-book, so success must come from the context. Gain = real minus placebo, per pair.

  python scripts/ci_run.py init --kd-run reports/knowledge_dependence/<run>
  python scripts/ci_run.py answer --run-dir RUN --reader qwen2.5-7b --batch-size 4
  python scripts/ci_run.py analyze --run-dir RUN
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kd_run as K  # noqa: E402
import lh_common as L  # noqa: E402
import lhf_run as F  # noqa: E402
import menu_common as M  # noqa: E402
import menu_run as R  # noqa: E402
import selqa_common as C  # noqa: E402

# ---- Pre-registered settings (docs/prereg_collateral_inference.md) -------------------------------------
READERS = ("qwen2.5-1.5b", "qwen2.5-7b", "qwen2.5-32b-awq")
BUDGET = "0.3"
TARGETS_PER_SOURCE = 5
MIN_RECOVERY_PAIRS = 100        # pairs a reader needs in its recovery set for a per-reader verdict
SEED = 20261119
OUT_ROOT = C.REPO_ROOT / "reports" / "collateral_inference"
SETTINGS = {"readers": READERS, "budget": BUDGET, "targets_per_source": TARGETS_PER_SOURCE,
            "min_recovery_pairs": MIN_RECOVERY_PAIRS, "seed": SEED, "resamples": F.RESAMPLES, "answer_tokens": L.TOKENS["answer"]}
# --------------------------------------------------------------------------------------------------------


def evidence_sentences(documents: str, evidence: Sequence[str]) -> List[str]:
    """The sentences of the documents that overlap any gold evidence span."""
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
    return [sents[k][2] for k in sorted(marked)]


def withheld(target: Dict, cut_text: str) -> bool:
    """True when the target has located evidence and none of its evidence sentences is in the cut."""
    ev = evidence_sentences(target["documents"], target["evidence"])
    return bool(ev) and not any(s in cut_text for s in ev)


def build_pairs(items: Sequence[Dict]) -> List[Dict]:
    by_patient: Dict[str, List[Dict]] = {}
    for it in items:
        by_patient.setdefault(it["patient_id"], []).append(it)
    ordered = sorted(items, key=lambda x: x["id"])
    pairs = []
    for src in ordered:
        cut = src["cuts"][BUDGET]
        candidates = sorted((t for t in by_patient[src["patient_id"]] if t["id"] != src["id"] and withheld(t, cut)), key=lambda x: x["id"])
        rng = random.Random(f"{SEED}:{src['id']}")
        chosen = rng.sample(candidates, min(TARGETS_PER_SOURCE, len(candidates)))
        others = [x for x in ordered if x["patient_id"] != src["patient_id"]]
        for tgt in sorted(chosen, key=lambda x: x["id"]):
            placebo = random.Random(f"{SEED}:placebo:{src['id']}>{tgt['id']}").choice(others)
            pairs.append({"pair": f"{src['id']}>{tgt['id']}", "patient_id": src["patient_id"], "source": src["id"],
                          "target": tgt["id"], "placebo": placebo["id"]})
    return pairs


def load_ident(run_dir: Path) -> Dict:
    ident = json.loads((run_dir / "manifest.json").read_text())["identity"]
    ident["run_dir"] = str(run_dir)
    return ident


def load_all(ident: Dict) -> Tuple[Path, Path, Dict, List[Dict], Dict[str, Dict]]:
    """The runs this one reads, the order-0 items (checked by hash against the confirmation run), and the stored pairs."""
    kd_dir = K.resolve(ident["kd_run"])
    kid = K.load_ident(kd_dir)
    fdir = K.resolve(kid["frontier_run"])
    fid = F.load_ident(fdir)
    items = F.load_items(fid)[0]
    by_id = {it["id"]: it for it in items}
    stored = C.read_jsonl(Path(ident["run_dir"]) / "pairs.jsonl")
    for p in stored:
        if (C.sha256_text(by_id[p["source"]]["cuts"][BUDGET]) != p["cut_sha"]
                or C.sha256_text(by_id[p["placebo"]]["cuts"][BUDGET]) != p["placebo_sha"]):
            raise SystemExit(f"pair {p['pair']} does not match what this run was initialized with")
    return kd_dir, fdir, fid, items, {p["pair"]: p for p in stored}


def cmd_init(args) -> Path:
    kd_dir = args.kd_run.resolve()
    kid = K.load_ident(kd_dir)
    if kid["dry_run"] != args.dry_run:
        raise SystemExit("a real run needs a real knowledge-dependence run, and a dry run a dry one")
    git = R.git_state(); R.require_clean(git, args.dry_run)
    fdir = K.resolve(kid["frontier_run"])
    fid = F.load_ident(fdir)
    missing = [r for r in READERS if r not in fid["readers"] or r not in kid["readers"]]
    if missing:
        raise SystemExit(f"these readers lack confirmation or closed-book answers: {missing}")
    items = F.load_items(fid)[0]
    by_id = {it["id"]: it for it in items}
    pairs = build_pairs(items)
    for p in pairs:
        p["cut_sha"] = C.sha256_text(by_id[p["source"]]["cuts"][BUDGET])
        p["placebo_sha"] = C.sha256_text(by_id[p["placebo"]]["cuts"][BUDGET])
    tag = "dryrun" if args.dry_run else "full"
    run_dir = args.out_root / f"{R.now()}-{(git['commit'] or 'nogit')[:7]}-{tag}"
    run_dir.mkdir(parents=True, exist_ok=False)
    rel = str(kd_dir.relative_to(C.REPO_ROOT)) if C.REPO_ROOT in kd_dir.parents else str(kd_dir)
    identity = {"experiment": "collateral-inference-gate", "prereg": "docs/prereg_collateral_inference.md", "git_commit": git["commit"],
                "dry_run": args.dry_run, "kd_run": rel, "kd_manifest_sha256": C.sha256_file(kd_dir / "manifest.json"),
                "frontier_manifest_sha256": C.sha256_file(fdir / "manifest.json"), "readers": list(READERS),
                "settings": SETTINGS, "prompts_sha256": L.PROMPTS_SHA}
    C.write_json_new(run_dir / "manifest.json", {"identity": identity, "created_utc": R.now()})
    R.write_jsonl(run_dir / "pairs.jsonl", pairs)
    C.append_jsonl(run_dir / "sessions.jsonl", {"stage": "init", "utc": R.now(), "host": socket.gethostname(), "dirty_paths": git["dirty_paths"]})
    sources = len({p["source"] for p in pairs})
    print(f"RUN_DIR={run_dir}\n{len(pairs)} pairs from {sources} source questions ({len(items)} items)", flush=True)
    return run_dir


def cmd_answer(args) -> None:
    ident = load_ident(args.run_dir)
    git = R.git_state(); R.require_clean(git, ident["dry_run"])
    if not ident["dry_run"] and git["commit"] != ident["git_commit"]:
        raise SystemExit(f"code is at {git['commit']}, but this run was initialized at {ident['git_commit']}")
    if args.reader not in ident["readers"]:
        raise SystemExit(f"--reader must be one of {ident['readers']}")
    _, _, _, items, pairs = load_all(ident)
    by_id = {it["id"]: it for it in items}
    jobs = []
    for pid, p in pairs.items():
        tgt = by_id[p["target"]]
        jobs.append((f"{pid}|real", L.qa_messages(by_id[p["source"]]["cuts"][BUDGET], tgt)))
        jobs.append((f"{pid}|placebo", L.qa_messages(by_id[p["placebo"]]["cuts"][BUDGET], tgt)))
    out_dir = args.run_dir / "answers" / args.reader
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "shard-0-of-1.jsonl"
    done = {r["id"] for r in C.read_jsonl(out)}
    todo = sorted((j for j in jobs if j[0] not in done), key=lambda j: sum(len(m["content"]) for m in j[1]))
    engine = F.make_chat(args.reader, ident["dry_run"], args.model_path, args.batch_size, args.awq_loader)
    if not (out_dir / "engine.json").exists():
        C.write_json_new(out_dir / "engine.json", {**engine.identity, "first_shard_utc": R.now()})
    C.append_jsonl(args.run_dir / "sessions.jsonl", {"stage": f"answer {args.reader}", "utc": R.now(), "host": socket.gethostname(),
                                                    "dirty_paths": git["dirty_paths"], "engine": engine.identity, "batch_size": args.batch_size})
    print(f"answer [{args.reader}]: {len(jobs)} jobs, {len(done)} done, {len(todo)} to go", flush=True)
    step = max(1, args.batch_size * 8)
    for start in range(0, len(todo), step):
        chunk = todo[start:start + step]
        texts = engine.generate([j[1] for j in chunk], L.TOKENS["answer"])
        with open(out, "a", encoding="utf-8") as f:
            for j, t in zip(chunk, texts):
                f.write(json.dumps({"id": j[0], "text": t}, ensure_ascii=False) + "\n")
            f.flush(); os.fsync(f.fileno())
        print(f"answer [{args.reader}] {len(done) + start + len(chunk)}/{len(jobs)}", flush=True)


def reader_verdict(ci: Sequence[float]) -> str:
    return "ABOVE ZERO" if ci[0] > 0 else ("BELOW ZERO" if ci[1] < 0 else "NOT SHOWN")


def gate_decision(largest_verdict: Optional[str], slope_verdict: Optional[str], any_above: bool) -> str:
    """CONTINUE: the largest reader recovers withheld facts and recovery rises with size. NARROW: it recovers them but
    no rise is shown. STOP: no reader recovers above the placebo (minimization holds in records)."""
    if largest_verdict is None:
        return "NOT DECIDABLE"
    if largest_verdict == "ABOVE ZERO" and slope_verdict == "RISES":
        return "CONTINUE"
    if largest_verdict == "ABOVE ZERO":
        return "NARROW"
    return "STOP" if not any_above else "NARROW"


def cmd_analyze(args) -> Path:
    ident = load_ident(args.run_dir)
    kd_dir, fdir, fid, items, pairs = load_all(ident)
    by_id = {it["id"]: it for it in items}
    res = {"run": args.run_dir.name, "generated_utc": R.now(), "blockers": ["dry run with stub models"] if ident["dry_run"] else [],
           "pairs": len(pairs), "sources": len({p["source"] for p in pairs.values()}), "readers": {}, "slope": None}
    res["cut_share_of_words"] = M.mean([len(by_id[p["source"]]["cuts"][BUDGET].split()) / max(1, len(by_id[p["source"]]["documents"].split()))
                                        for p in pairs.values()])
    gains: Dict[str, List[Dict]] = {}
    for r in ident["readers"]:
        fans = F.read_answers(fdir, r)
        closed = K.read_rows(kd_dir / "answers" / r / "closed" / "shard-0-of-1.jsonl", "text")
        got = K.read_rows(args.run_dir / "answers" / r / "shard-0-of-1.jsonl", "text")
        if not all(f"{pid}|{k}" in got for pid in pairs for k in ("real", "placebo")):
            res["blockers"].append(f"answers incomplete for {r}")
            continue
        rows_all, rows_rec = [], []
        for pid, p in pairs.items():
            tgt = by_id[p["target"]]
            whole_ok = L.correct(fans[F.job_id(tgt, "whole")], tgt)
            closed_ok = L.correct(closed[f"{tgt['id']}|closed"], tgt)
            real = 1.0 if L.correct(got[f"{pid}|real"], tgt) else 0.0
            placebo = 1.0 if L.correct(got[f"{pid}|placebo"], tgt) else 0.0
            row = {"patient_id": p["patient_id"], "real": real, "placebo": placebo, "d": real - placebo, "closed": 1.0 if closed_ok else 0.0}
            rows_all.append(row)
            if whole_ok and not closed_ok:
                rows_rec.append(row)
        entry = {"params_b": F.params_b(r), "pairs": len(rows_all), "recovery_pairs": len(rows_rec),
                 "all_pairs": {k: M.mean([x[k] for x in rows_all]) for k in ("real", "placebo", "closed")}}
        if rows_rec:
            g, ci = F.cluster_mean_ci(rows_rec, "d")
            entry.update({"recovery_real": M.mean([x["real"] for x in rows_rec]), "recovery_placebo": M.mean([x["placebo"] for x in rows_rec]),
                          "gain": g, "gain_ci": ci,
                          "verdict": reader_verdict(ci) if len(rows_rec) >= MIN_RECOVERY_PAIRS else "UNDERPOWERED"})
            gains[r] = rows_rec
        res["readers"][r] = entry
    if len(gains) >= 2:
        sizes = {r: math.log2(F.params_b(r)) for r in gains}
        c0 = sum(sizes.values()) / len(sizes)
        rows = [{"patient_id": x["patient_id"], "c": sizes[r] - c0, "loss": x["d"]} for r, xs in gains.items() for x in xs]
        fit = M.cluster_bootstrap_ols(rows, lambda z: [1.0, z["c"]], 1, resamples=F.RESAMPLES)
        verdict = "RISES" if fit["ci_low"] > 0 else ("FALLS" if fit["ci_high"] < 0 else "NOT SHOWN")
        res["slope"] = {"estimate": fit["estimate"], "ci": [fit["ci_low"], fit["ci_high"]], "verdict": verdict}
    largest = max(ident["readers"], key=F.params_b)
    lv = res["readers"].get(largest, {}).get("verdict")
    any_above = any(v.get("verdict") == "ABOVE ZERO" for v in res["readers"].values())
    res["gate"] = {"decision": gate_decision(lv, res["slope"]["verdict"] if res["slope"] else None, any_above),
                   "largest_reader": largest, "largest_verdict": lv}
    md = R.write_report(args.run_dir, "analysis", res, render(res))
    print(f"ANALYSIS={md}\nGATE={res['gate']['decision']}", flush=True)
    return md


def render(res: Dict) -> str:
    f = R.fmt
    status = "NOT VALID: " + "; ".join(res["blockers"]) if res["blockers"] else "VALID"
    g = res["gate"]
    out = [f"# Collateral inference, gate experiment: {res['run']}", "", f"**{status}**", "",
           f"**Gate: {g['decision']}** ({g['largest_reader']}: {g['largest_verdict']}; slope: {res['slope']['verdict'] if res['slope'] else 'n/a'})", "",
           f"{res['pairs']} pairs from {res['sources']} source questions; each source's {float(BUDGET):.0%} cut averages "
           f"{res['cut_share_of_words']:.0%} of the record's words and contains none of the target's evidence sentences.", "",
           "## Recovery of withheld facts", "",
           "Recovery pairs: targets the reader answers correctly with the whole record and wrongly closed-book. "
           "Gain: real minus placebo (a cut about a different patient), per pair; 95% interval resampling patients.", "",
           "| Reader | Recovery pairs | Real | Placebo | Gain (95% CI) | Verdict | All pairs: real / placebo / closed |", "|---|---:|---:|---:|---|---|---|"]
    for r, v in res["readers"].items():
        a = v["all_pairs"]
        if "gain" in v:
            out.append(f"| {r} | {v['recovery_pairs']} | {v['recovery_real']:.3f} | {v['recovery_placebo']:.3f} | "
                       f"{f(v['gain'], 3, True)} ({f(v['gain_ci'][0], 3, True)} to {f(v['gain_ci'][1], 3, True)}) | **{v['verdict']}** | "
                       f"{a['real']:.3f} / {a['placebo']:.3f} / {a['closed']:.3f} |")
        else:
            out.append(f"| {r} | 0 | | | | | {a['real']:.3f} / {a['placebo']:.3f} / {a['closed']:.3f} |")
    if res["slope"]:
        s = res["slope"]
        out += ["", f"Gain per doubling of size: {f(s['estimate'], 3, True)} ({f(s['ci'][0], 3, True)} to {f(s['ci'][1], 3, True)}); **{s['verdict']}**."]
    return "\n".join(out) + "\n"


# ---- demo ----------------------------------------------------------------------------------------------

def tiny_bench(path: Path) -> Path:
    """Three invented patients whose questions have distinct evidence sentences (not LongHealth content)."""
    rng = random.Random(11)
    words = "fever cough anemia warfarin insulin biopsy relapse stent dialysis sepsis lymphoma infusion".split()
    bench = {}
    for p in range(3):
        sentences = [f"Finding {k} for case {p} was {rng.choice(words)} with {rng.choice(words)}." for k in range(40)]
        text = " ".join(sentences)
        qs = []
        for n in range(5):
            target = sentences[5 + 7 * n]
            s = text.index(target) / len(text); e = (text.index(target) + len(target)) / len(text)
            opts = rng.sample(words, 5)
            qs.append({"No": n, "question": f"What was finding {5 + 7 * n} in case {p}?", **{f"answer_{l}": o for l, o in zip("abcde", opts)},
                       "correct": opts[n % 5], "answer_location": {"text_0": {"start": [s], "end": [e]}}})
        bench[f"patient_{p:02d}"] = {"texts": {"text_0": text}, "name": "x", "birthday": "x", "diagnosis": "x", "questions": qs}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(bench))
    return path


def demo_runs(root: Path) -> Path:
    """A dry confirmation run and knowledge-dependence run on the tiny benchmark, with stub answers for the gate readers."""
    bench = tiny_bench(root / "bench.json")
    fdir = F.cmd_init(argparse.Namespace(bench=bench, dry_run=True, families=("qwen2.5",), patients=None, out_root=root / "frontier"))
    for r in READERS:
        F.cmd_answer(argparse.Namespace(run_dir=fdir, reader=r, shard="0/1", model_path=None, batch_size=4, awq_loader="autoawq"))
    kd = K.cmd_init(argparse.Namespace(frontier_run=fdir, dry_run=True, out_root=root / "kd"))
    for r in READERS:
        K.cmd_answer(argparse.Namespace(run_dir=kd, reader=r, condition="closed", model_path=None, batch_size=4, awq_loader="autoawq"))
    return kd


def cmd_demo(args) -> Path:
    root = Path(args.out_root); root.mkdir(parents=True, exist_ok=True)
    kd = demo_runs(root)
    run = cmd_init(argparse.Namespace(kd_run=kd, dry_run=True, out_root=root / "runs"))
    for r in READERS:
        cmd_answer(argparse.Namespace(run_dir=run, reader=r, model_path=None, batch_size=4, awq_loader="autoawq"))
    return cmd_analyze(argparse.Namespace(run_dir=run))


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Collateral inference, gate experiment.")
    sub = p.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("init")
    i.add_argument("--kd-run", type=Path, required=True)
    i.add_argument("--dry-run", action="store_true")
    i.add_argument("--out-root", type=Path, default=OUT_ROOT)
    a = sub.add_parser("answer")
    a.add_argument("--run-dir", type=Path, required=True)
    a.add_argument("--reader", required=True, choices=F.all_readers())
    a.add_argument("--model-path")
    a.add_argument("--batch-size", type=int, default=2)
    a.add_argument("--awq-loader", choices=M.AWQ_LOADERS, default="autoawq")
    z = sub.add_parser("analyze"); z.add_argument("--run-dir", type=Path, required=True)
    d = sub.add_parser("demo"); d.add_argument("--out-root", default="/tmp/ci_demo")
    args = p.parse_args(argv)
    {"init": cmd_init, "answer": cmd_answer, "analyze": cmd_analyze, "demo": cmd_demo}[args.cmd](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
