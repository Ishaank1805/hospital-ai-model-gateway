#!/usr/bin/env python3
"""Analysis and decision rule for a selqa300 run (docs/prereg_selector_qa_300.md).

  python scripts/selqa_report.py reports/selqa300/RUN_ID

Writes report.md and report.json into the run directory, or report-<UTC time>.* if those exist.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selqa_common as C  # noqa: E402

# ---- Decision rule. Pre-registered: do not change once a full run has been submitted. ----
PRIMARY_METRIC = "squad_f1"
SECONDARY_METRICS = ("legacy_f1", "entity_recall")
NONINFERIORITY_MARGIN = 0.02
N_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261105
PRE_REGISTERED = (
    ("H1", "pubmedbert_selector", "full_note", "noninferiority"),
    ("H2", "pubmedbert_selector", "random_matched", "superiority"),
)
DESCRIPTIVE = (
    ("pubmedbert_selector", "lead_matched"),
    ("pubmedbert_selector", "section_minimizer"),
    ("pubmedbert_selector", "laya_tuned"),
    ("pubmedbert_selector", "laya_base"),
    ("laya_tuned", "full_note"),
    ("section_minimizer", "full_note"),
    ("random_matched", "full_note"),
)
# -------------------------------------------------------------------------------------------

ARCHIVE = C.PORTED_ISHAAN / "downstream_qa_summary_n100.json"
ARCHIVE_NAMES = {"Full Note": "full_note", "Section Minimizer": "section_minimizer",
                 "Trained Selector": "pubmedbert_selector"}
LABELS = {"full_note": "Full note", "section_minimizer": "Section rule", "pubmedbert_selector": "PubMedBERT selector",
          "random_matched": "Random, matched", "lead_matched": "Lead, matched", "laya_tuned": "Laya tuned",
          "laya_base": "Laya base"}


def _mean(values: Sequence[Optional[float]]) -> Optional[float]:
    present = [v for v in values if v is not None]
    return sum(present) / len(present) if present else None


def _fmt(x: Optional[float], digits: int = 3, signed: bool = False) -> str:
    if x is None:
        return "–"
    return f"{x:+.{digits}f}" if signed else f"{x:.{digits}f}"


def _ci(res: Optional[Dict]) -> str:
    return "–" if res is None else f"{_fmt(res['ci_low'], signed=True)} to {_fmt(res['ci_high'], signed=True)}"


def summarize(preds: Sequence[dict], conditions: Sequence[str]) -> Dict[str, Dict]:
    out = {}
    for cond in conditions:
        rows = [r for r in preds if r["condition"] == cond]
        out[cond] = {
            "n": len(rows),
            **{m: _mean([r.get(m) for r in rows]) for m in
               ("squad_f1", "legacy_f1", "entity_recall", "rouge1", "rougeL", "disclosure", "context_tokens",
                "legacy_reduction_pct")},
            "placeholder_rate": _mean([1.0 if r["context_is_placeholder"] else 0.0 for r in rows]),
            "hit_limit_rate": _mean([1.0 if r["hit_limit"] else 0.0 for r in rows]),
        }
    return out


def contrast(by_patient: Dict[str, Dict[str, dict]], a: str, b: str, metric: str,
             task: Optional[str] = None) -> Optional[Dict]:
    diffs, strata = [], []
    for conds in by_patient.values():
        if a in conds and b in conds and conds[a].get(metric) is not None and conds[b].get(metric) is not None:
            if task is not None and conds[a]["task"] != task:
                continue
            diffs.append(conds[a][metric] - conds[b][metric])
            strata.append(conds[a]["task"])
    if not diffs:
        return None
    return {"a": a, "b": b, "metric": metric, **C.paired_bootstrap(diffs, strata, N_RESAMPLES, BOOTSTRAP_SEED)}


def verdict_blockers(manifest: Dict, sessions: Sequence[dict], complete: bool) -> List[str]:
    ident = manifest["identity"]
    reasons = []
    if ident.get("dry_run"):
        reasons.append("dry run with stub models")
    if ident.get("limit"):
        reasons.append(f"smoke test on {ident['limit']} patients")
    test_set = ident["data"].get("test_set", "original")
    try:
        pinned = C.pinned_test_set(test_set)
    except SystemExit:
        pinned = None
    if pinned is None or ident["data"]["sha256"] != pinned["sha256"] or ident["data"]["patients"] != pinned["patients"]:
        reasons.append(f"not the pinned {test_set} test set")
    if not complete:
        reasons.append("incomplete run")
    if not ident.get("git_commit"):
        reasons.append("not run from a git commit")
    if any(s.get("dirty_paths") for s in sessions):
        reasons.append("run from uncommitted code")
    return reasons


def reproduction(preds: Sequence[dict]) -> List[Dict]:
    if not ARCHIVE.exists():
        return []
    rows = []
    for arch in json.loads(ARCHIVE.read_text()):
        cond = ARCHIVE_NAMES.get(arch.get("Condition"))
        sub = [r for r in preds if r["condition"] == cond and r["index"] < 100]
        if not cond or not sub:
            continue
        ent = _mean([r["entity_recall"] for r in sub])
        rows.append({"condition": cond, "n": len(sub),
                     "legacy_f1_now": _mean([r["legacy_f1"] for r in sub]), "legacy_f1_archived": arch.get("Token F1"),
                     "entity_recall_pct_now": None if ent is None else 100 * ent,
                     "entity_recall_pct_archived": arch.get("Entity Recall (%)"),
                     "reduction_pct_now": _mean([r["legacy_reduction_pct"] for r in sub]),
                     "reduction_pct_archived": arch.get("Token Reduction (%)")})
    return rows


def analyse(run_dir: Path) -> Dict:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    sessions = C.read_jsonl(run_dir / "sessions.jsonl")
    preds = C.read_jsonl(run_dir / "predictions.jsonl")
    keys = [(r["patient_id"], r["condition"]) for r in preds]
    if len(set(keys)) != len(keys):
        raise SystemExit(f"{run_dir}/predictions.jsonl has duplicate (patient, condition) rows")
    conditions = manifest["identity"]["conditions"]
    patients = manifest["identity"]["data"]["patients"]
    complete = len(preds) == patients * len(conditions)
    blockers = verdict_blockers(manifest, sessions, complete)

    by_patient: Dict[str, Dict[str, dict]] = {}
    for r in preds:
        by_patient.setdefault(r["patient_id"], {})[r["condition"]] = r

    hypotheses = []
    for name, a, b, kind in PRE_REGISTERED:
        res = contrast(by_patient, a, b, PRIMARY_METRIC)
        if res is None:
            verdict = "NO DATA"
        elif blockers:
            verdict = "WITHHELD"
        elif kind == "noninferiority":
            verdict = C.verdict_noninferiority(res["ci_low"], res["ci_high"], NONINFERIORITY_MARGIN)
        else:
            verdict = C.verdict_superiority(res["ci_low"], res["ci_high"])
        secondary = {m: contrast(by_patient, a, b, m) for m in SECONDARY_METRICS}
        hypotheses.append({"name": name, "a": a, "b": b, "kind": kind, "primary": res, "verdict": verdict,
                           "secondary": secondary})

    descriptive = []
    for a, b in DESCRIPTIVE:
        if a in conditions and b in conditions:
            descriptive.append({"a": a, "b": b, **{m: contrast(by_patient, a, b, m)
                                                   for m in (PRIMARY_METRIC,) + SECONDARY_METRICS}})

    tasks = sorted({r["task"] for r in preds})
    by_task = {t: {c: _mean([r[PRIMARY_METRIC] for r in preds if r["task"] == t and r["condition"] == c])
                   for c in conditions} for t in tasks}
    task_contrasts = {t: {name: contrast(by_patient, a, b, PRIMARY_METRIC, task=t) for name, a, b, _ in PRE_REGISTERED}
                      for t in tasks}

    length_matching = {}
    for cond in C.MATCHED_CONDITIONS:
        pairs = [(conds[cond]["context_tokens"], conds["pubmedbert_selector"]["context_tokens"])
                 for conds in by_patient.values() if cond in conds and "pubmedbert_selector" in conds]
        if pairs:
            length_matching[cond] = {"n": len(pairs), "mean_diff": _mean([a - b for a, b in pairs]),
                                     "mean_abs_diff": _mean([abs(a - b) for a, b in pairs]),
                                     "selector_mean": _mean([b for _, b in pairs]),
                                     "above_target_rate": _mean([1.0 if a > b else 0.0 for a, b in pairs])}

    bands = []
    for _, _, label in C.ID_BANDS:
        in_band = {pid: conds for pid, conds in by_patient.items() if C.id_band(pid) == label}
        if in_band:
            bands.append({"band": label, "n": len(in_band),
                          **{name: contrast(in_band, a, b, PRIMARY_METRIC) for name, a, b, _ in PRE_REGISTERED}})

    repeats = C.read_jsonl(run_dir / "repeat.jsonl")
    is_original = manifest["identity"]["data"].get("test_set", "original") == "original"
    return {
        "run": run_dir.name, "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "status": "VERDICTS GIVEN" if not blockers else "NO VERDICT: " + "; ".join(blockers),
        "blockers": blockers, "complete": complete, "rows": len(preds),
        "expected_rows": patients * len(conditions),
        "rule": {"primary_metric": PRIMARY_METRIC, "noninferiority_margin": NONINFERIORITY_MARGIN,
                 "resamples": N_RESAMPLES, "seed": BOOTSTRAP_SEED},
        "identity": manifest["identity"],
        "summary": summarize(preds, conditions),
        "hypotheses": hypotheses, "descriptive": descriptive,
        "by_task": by_task, "task_contrasts": task_contrasts,
        "length_matching": length_matching,
        "by_id_band": bands,
        "reproduction_first_100": reproduction(preds) if is_original else [],
        "repeatability": {"pairs": len(repeats), "identical": sum(1 for r in repeats if r["same_as_first"])},
    }


def render(res: Dict) -> str:
    ident = res["identity"]
    conds = ident["conditions"]
    test_set = ident["data"].get("test_set", "original")
    lines = [f"# Selector downstream QA, {test_set} test set: {res['run']}", "",
             f"**{res['status']}**", "",
             f"Rows: {res['rows']} of {res['expected_rows']}. Selector `{ident['selector'].get('variant', 'original')}`. "
             f"Commit `{(ident.get('git_commit') or 'none')[:7]}`. "
             f"Reader `{ident['reader']['id']}` at `{(ident['reader'].get('revision') or 'none')[:8]}`. "
             f"Data SHA-256 `{ident['data']['sha256'][:12]}…`, {ident['data']['patients']} patients. "
             f"Primary metric: {res['rule']['primary_metric']}; paired bootstrap within task, "
             f"{res['rule']['resamples']:,} resamples.", "",
             "## Pre-registered verdicts", "",
             "| | Contrast | Δ SQuAD F1 | 95% CI | Verdict | Δ original F1 | Δ entity recall |",
             "|---|---|---:|---|---|---:|---:|"]
    for h in res["hypotheses"]:
        p = h["primary"]
        rule = (f"non-inferiority, margin {res['rule']['noninferiority_margin']}" if h["kind"] == "noninferiority"
                else "superiority")
        sec = h["secondary"]
        lines.append(f"| {h['name']} | {LABELS[h['a']]} − {LABELS[h['b']]} ({rule}) | "
                     f"{_fmt(p and p['mean_diff'], signed=True)} | {_ci(p)} | **{h['verdict']}** | "
                     f"{_fmt(sec['legacy_f1'] and sec['legacy_f1']['mean_diff'], signed=True)} | "
                     f"{_fmt(sec['entity_recall'] and sec['entity_recall']['mean_diff'], signed=True)} |")

    lines += ["", "## Conditions", "",
              "| Condition | n | SQuAD F1 | Original F1 | Entity recall | ROUGE-L | Share of note sent | "
              "Context tokens | Placeholder | Hit 100-token cap |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for c in conds:
        s = res["summary"][c]
        lines.append(f"| {LABELS[c]} | {s['n']} | {_fmt(s['squad_f1'])} | {_fmt(s['legacy_f1'])} | "
                     f"{_fmt(s['entity_recall'])} | {_fmt(s['rougeL'])} | {_fmt(s['disclosure'], 2)} | "
                     f"{_fmt(s['context_tokens'], 0)} | {_fmt(s['placeholder_rate'], 3)} | {_fmt(s['hit_limit_rate'], 3)} |")

    lines += ["", "## Other contrasts (descriptive)", "",
              "| A − B | Δ SQuAD F1 | 95% CI | Δ original F1 | 95% CI | Δ entity recall | 95% CI |",
              "|---|---:|---|---:|---|---:|---|"]
    for d in res["descriptive"]:
        cells = []
        for m in (PRIMARY_METRIC,) + SECONDARY_METRICS:
            cells += [_fmt(d[m] and d[m]["mean_diff"], signed=True), _ci(d[m])]
        lines.append(f"| {LABELS[d['a']]} − {LABELS[d['b']]} | " + " | ".join(cells) + " |")

    lines += ["", "## SQuAD F1 by task", "", "| Task | " + " | ".join(LABELS[c] for c in conds) +
              " | H1 Δ (CI) | H2 Δ (CI) |", "|---|" + "---:|" * len(conds) + "---|---|"]
    for task, means in res["by_task"].items():
        tc = res["task_contrasts"][task]
        h_cells = [f"{_fmt(tc[n] and tc[n]['mean_diff'], signed=True)} ({_ci(tc[n])})" for n in ("H1", "H2")]
        lines.append(f"| {task} | " + " | ".join(_fmt(means[c]) for c in conds) + " | " + " | ".join(h_cells) + " |")

    if res["length_matching"]:
        lines += ["", "## Length matching", "",
                  "Per patient, matched context tokens minus the selector's. Near zero on average means H2 compares "
                  "equal amounts of text.", "",
                  "| Condition | Mean difference | Mean absolute difference | Selector mean | Above target |",
                  "|---|---:|---:|---:|---:|"]
        for c, m in res["length_matching"].items():
            lines.append(f"| {LABELS[c]} | {_fmt(m['mean_diff'], 1, signed=True)} | {_fmt(m['mean_abs_diff'], 1)} | "
                         f"{_fmt(m['selector_mean'], 1)} | {_fmt(100 * m['above_target_rate'], 1)}% |")

    if res.get("by_id_band"):
        lines += ["", "## By patient-ID band (descriptive)", "",
                  "The selector was trained on patients with IDs up to 21,096; the bands show whether its effect holds "
                  "further along the dataset.", "",
                  "| Band | n | H1 Δ SQuAD F1 (CI) | H2 Δ SQuAD F1 (CI) |", "|---|---:|---|---|"]
        for b in res["by_id_band"]:
            cells = [f"{_fmt(b[n] and b[n]['mean_diff'], signed=True)} ({_ci(b[n])})" for n in ("H1", "H2")]
            lines.append(f"| {b['band']} | {b['n']} | " + " | ".join(cells) + " |")

    rep = res["reproduction_first_100"]
    if rep:
        lines += ["", "## Reproduction check: first 100 patients against ishaan@fb933ed", "",
                  "Same prompt, reader and selector code as the original run, original metric. Descriptive only.", "",
                  "| Condition | n | Original F1 now | Archived | Entity recall % now | Archived | Token reduction % now | Archived |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rep:
            lines.append(f"| {LABELS[r['condition']]} | {r['n']} | {_fmt(r['legacy_f1_now'], 4)} | {_fmt(r['legacy_f1_archived'], 4)} | "
                         f"{_fmt(r['entity_recall_pct_now'], 2)} | {_fmt(r['entity_recall_pct_archived'], 2)} | "
                         f"{_fmt(r['reduction_pct_now'], 2)} | {_fmt(r['reduction_pct_archived'], 2)} |")

    rp = res["repeatability"]
    lines += ["", "## Repeatability", "",
              f"{rp['identical']} of {rp['pairs']} re-answered (patient, condition) pairs gave an identical answer.", ""]
    return "\n".join(lines)


def write_report(run_dir: Path) -> Path:
    res = analyse(Path(run_dir))
    md_path, json_path = run_dir / "report.md", run_dir / "report.json"
    if md_path.exists() or json_path.exists():
        md_path = run_dir / f"report-{res['generated_utc']}.md"
        json_path = run_dir / f"report-{res['generated_utc']}.json"
    C.write_json_new(json_path, res)
    with open(md_path, "x", encoding="utf-8") as f:
        f.write(render(res))
    return md_path


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    print(write_report(Path(sys.argv[1])))
