#!/usr/bin/env python3
"""Compare the selector condition of two selqa runs on the same patients (docs/prereg_retrain_wide.md).

  python scripts/retrain_compare.py reports/selqa_fresh/RUN_WIDE reports/selqa_fresh/RUN_NARROW

Pairs every patient's selector answer across the two runs and tests "run A's selector scores higher
than run B's" (superiority, paired bootstrap within task, the same settings as the main report). The
verdict is withheld unless both runs are complete, valid, on the same pinned test set, with the same
reader. As a check that only the selector differs, it reports how often the two runs' full-note
answers are identical. Writes reports/retrain/compare-<A>-vs-<B>-<time>.md and .json.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
import selqa_common as C  # noqa: E402
import selqa_report as R  # noqa: E402

OUT_ROOT = C.REPO_ROOT / "reports" / "retrain"
METRICS = ("squad_f1", "legacy_f1", "entity_recall")


def load(run_dir: Path) -> Dict:
    manifest = json.loads((run_dir / "manifest.json").read_text())
    preds = C.read_jsonl(run_dir / "predictions.jsonl")
    ident = manifest["identity"]
    complete = len(preds) == ident["data"]["patients"] * len(ident["conditions"])
    return {"dir": run_dir, "identity": ident, "preds": preds,
            "blockers": R.verdict_blockers(manifest, C.read_jsonl(run_dir / "sessions.jsonl"), complete),
            "by": {(r["patient_id"], r["condition"]): r for r in preds}}


def compare(a: Dict, b: Dict) -> Dict:
    ia, ib = a["identity"], b["identity"]
    problems: List[str] = []
    if ia["data"]["sha256"] != ib["data"]["sha256"]:
        problems.append("the runs used different test sets")
    if ia["reader"] != ib["reader"]:
        problems.append("the runs used different readers")
    if ia["selector"].get("variant") == ib["selector"].get("variant"):
        problems.append("both runs used the same selector")
    for label, run in (("A", a), ("B", b)):
        problems += [f"run {label}: {x}" for x in run["blockers"]]
    patients = sorted({pid for pid, c in a["by"] if c == "pubmedbert_selector"} &
                      {pid for pid, c in b["by"] if c == "pubmedbert_selector"})
    full_same = [a["by"][(p, "full_note")]["answer"] == b["by"][(p, "full_note")]["answer"]
                 for p in patients if (p, "full_note") in a["by"] and (p, "full_note") in b["by"]]
    tasks = [a["by"][(p, "pubmedbert_selector")]["task"] for p in patients]
    results = {}
    for m in METRICS:
        diffs = [a["by"][(p, "pubmedbert_selector")][m] - b["by"][(p, "pubmedbert_selector")][m] for p in patients]
        results[m] = C.paired_bootstrap(diffs, tasks, R.N_RESAMPLES, R.BOOTSTRAP_SEED) if diffs else None
    primary = results[R.PRIMARY_METRIC]
    verdict = "WITHHELD" if problems or primary is None else C.verdict_superiority(primary["ci_low"], primary["ci_high"])
    bands = []
    for _, _, label in C.ID_BANDS:
        members = [i for i, p in enumerate(patients) if C.id_band(p) == label]
        if members:
            d = [a["by"][(patients[i], "pubmedbert_selector")][R.PRIMARY_METRIC]
                 - b["by"][(patients[i], "pubmedbert_selector")][R.PRIMARY_METRIC] for i in members]
            bands.append({"band": label, "n": len(members), **C.paired_bootstrap(d, [tasks[i] for i in members],
                                                                                  R.N_RESAMPLES, R.BOOTSTRAP_SEED)})
    def share(run):
        values = [run["by"][(p, "pubmedbert_selector")]["disclosure"] for p in patients]
        return sum(values) / len(values) if values else None
    return {"run_a": a["dir"].name, "run_b": b["dir"].name,
            "selector_a": ia["selector"].get("variant"), "selector_b": ib["selector"].get("variant"),
            "test_set": ia["data"].get("test_set", "original"), "patients": len(patients),
            "problems": problems, "verdict": verdict, "results": results, "by_id_band": bands,
            "full_note_identical": (sum(full_same) / len(full_same)) if full_same else None,
            "share_sent": {"a": share(a), "b": share(b)}}


def render(res: Dict) -> str:
    f = lambda x, s=True: "\u2013" if x is None else (f"{x:+.3f}" if s else f"{x:.3f}")
    lines = [f"# Selector comparison: {res['selector_a']} \u2212 {res['selector_b']} on the {res['test_set']} test set", "",
             f"**{res['verdict']}**" + (": " + "; ".join(res["problems"]) if res["problems"] else ""), "",
             f"Run A `{res['run_a']}` (selector {res['selector_a']}), run B `{res['run_b']}` (selector {res['selector_b']}), "
             f"{res['patients']} patients paired. Superiority test on SQuAD F1, paired bootstrap within task, "
             f"{R.N_RESAMPLES:,} resamples.", "",
             "| Metric | \u0394 (A \u2212 B) | 95% CI |", "|---|---:|---|"]
    for m, v in res["results"].items():
        lines.append(f"| {m} | {f(v and v['mean_diff'])} | {f(v and v['ci_low'])} to {f(v and v['ci_high'])} |")
    same = res["full_note_identical"]
    same_text = "\u2013" if same is None else f"{same:.0%}"
    lines += ["", f"Share of note sent: A {f(res['share_sent']['a'], False)}, B {f(res['share_sent']['b'], False)}. "
              f"Full-note answers identical across the two runs: {same_text} "
              "(should be close to 100%, since only the selector differs).", ""]
    if res["by_id_band"]:
        lines += ["## By patient-ID band (descriptive)", "", "| Band | n | \u0394 SQuAD F1 | 95% CI |", "|---|---:|---:|---|"]
        for b in res["by_id_band"]:
            lines.append(f"| {b['band']} | {b['n']} | {f(b['mean_diff'])} | {f(b['ci_low'])} to {f(b['ci_high'])} |")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) not in (2, 3):
        raise SystemExit(__doc__)
    a, b = load(Path(argv[0])), load(Path(argv[1]))
    out_root = Path(argv[2]) if len(argv) == 3 else OUT_ROOT
    res = compare(a, b)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    res["generated_utc"] = stamp
    out_root.mkdir(parents=True, exist_ok=True)
    base = out_root / f"compare-{res['selector_a']}-vs-{res['selector_b']}-{res['test_set']}-{stamp}"
    C.write_json_new(base.with_suffix(".json"), res)
    with open(base.with_suffix(".md"), "x", encoding="utf-8") as fh:
        fh.write(render(res))
    print(base.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
