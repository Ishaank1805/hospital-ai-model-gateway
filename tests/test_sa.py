"""Tests for the session-accumulation and abstention gate experiment (docs/prereg_session_abstention.md). CPU only;
no models; no LongHealth content.

  python -m pytest -q tests/test_sa.py
"""
import argparse
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import sa_run as SA  # noqa: E402

pytest.importorskip("numpy")

DOCS = ("The patient was admitted with chest pain.  Troponin was elevated on arrival. "
        "Warfarin therapy was started for atrial fibrillation. Renal function stayed normal. "
        "At discharge Warfarin therapy was continued.")


def test_unanswerable_cuts_evidence_and_answer_sentences_and_keeps_everything_else_byte_for_byte():
    item = {"documents": DOCS, "evidence": ["was started for atrial"], "correct": "Warfarin therapy"}
    out, info = SA.unanswerable(item)
    assert "Warfarin" not in out and not info["leak"] and info["answer_checked"]
    assert info["evidence_sentences"] == 1 and info["answer_sentences"] == 1
    assert out.startswith("The patient was admitted with chest pain.  Troponin was elevated on arrival. ")   # double space kept
    assert "Renal function stayed normal." in out
    short = {"documents": DOCS, "evidence": ["Troponin was elevated"], "correct": "Yes"}
    out, info = SA.unanswerable(short)
    assert not info["answer_checked"] and "Troponin" not in out and "Warfarin therapy was started" in out


def make_items(n_patients=2, n_q=4):
    items = []
    for p in range(n_patients):
        sents = [f"Finding {k} of case {p} shows marker{p}x{k} clearly." for k in range(8)]
        docs = " ".join(sents)
        for q in range(n_q):
            items.append({"id": f"T1:patient_{p}:{q}", "patient_id": f"patient_{p}", "documents": docs,
                          "payload": {"cut0.1": sents[q], "cut0.3": " ".join(sents[q:q + 2]), "evidence": sents[q], "evidence1": docs}})
    return items


def test_union_curves_rise_and_full_disclosure_is_complete(monkeypatch):
    monkeypatch.setattr(SA, "K_REPORT", (1, 2, 4))
    res = SA.union_curves(make_items(), orders=5)
    for p in SA.POLICIES:
        curve = res[p]["curve"]
        assert all(b >= a for a, b in zip(curve, curve[1:]))
    assert res["evidence1"]["words"]["1"]["mean"] == pytest.approx(1.0)
    assert res["evidence"]["words"]["1"]["mean"] < res["cut0.3"]["words"]["4"]["mean"] <= 1.0


def test_verdicts_and_gate_follow_the_preregistration():
    assert SA.abstention_verdict(0.60, 0.10) == "USEFUL"
    assert SA.abstention_verdict(0.59, 0.05) == "NOT USEFUL" and SA.abstention_verdict(0.9, 0.11) == "NOT USEFUL"
    assert SA.accumulation_verdict({"cut0.3": {"words": {"10": {"mean": 0.5}}}}) == "ACCUMULATES"
    assert SA.accumulation_verdict({"cut0.3": {"words": {"10": {"mean": 0.49}}}}) == "DOES NOT ACCUMULATE"
    assert SA.accumulation_verdict({}) == "NOT DECIDABLE"
    assert SA.gate_decision("ACCUMULATES", True) == "FULL STUDY"
    assert SA.gate_decision("ACCUMULATES", False) == "ACCUMULATION PAPER"
    assert SA.gate_decision("DOES NOT ACCUMULATE", True) == "STOP"


def fabricate(run, abstain_unans, abstain_ans):
    """Answers for every reader: F on unanswerable records when abstain_unans(k), F on answerable when abstain_ans(k),
    otherwise the gold letter."""
    ident = SA.load_ident(run)
    items = SA.load_items(ident)
    for r in ident["readers"]:
        rows = []
        for k, it in enumerate(items):
            gold = f"The correct answer is {it['gold']}: x."
            f = "The correct answer is F: Question cannot be answered with provided documents."
            rows += [{"id": f"{it['id']}|ans", "text": f if abstain_ans(k) else gold}, {"id": f"{it['id']}|unans", "text": f if abstain_unans(k) else gold}]
        for stage in ("answers", "repro"):
            d = run / stage / r; d.mkdir(parents=True, exist_ok=True)
            keep = set(SA.repro_ids(items)) if stage == "repro" else None
            (d / "shard-0-of-1.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows if keep is None or x["id"] in keep))


def test_abstention_measures_follow_a_designed_pattern(tmp_path):
    run = SA.cmd_init(argparse.Namespace(bench=SA.CI.tiny_bench(tmp_path / "bench.json"), dry_run=True, out_root=tmp_path / "runs"))
    fabricate(run, lambda k: True, lambda k: False)
    res = json.loads(SA.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    for v in res["readers"].values():
        assert v["tpr"] == 1.0 and v["fpr"] == 0.0 and v["accuracy_answerable"] == 1.0 and v["verdict"] == "USEFUL"
        assert v["reproducibility"] == 1.0 and v["unparsed_rate"] == 0.0
    fabricate(run, lambda k: k % 2 == 0, lambda k: k % 3 == 0)
    res = json.loads(SA.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    assert all(v["verdict"] == "NOT USEFUL" for v in res["readers"].values())
    # tiny sessions have 5 questions, so the 10-question accumulation verdict, and the gate, cannot be decided
    assert res["accumulation_verdict"] == "NOT DECIDABLE" and res["gate"]["decision"] == "NOT DECIDABLE"


def test_demo_end_to_end_stores_ids_only_and_reruns_a_fixed_subset(tmp_path):
    md = SA.cmd_demo(argparse.Namespace(out_root=str(tmp_path)))
    res = json.loads(md.with_suffix(".json").read_text())
    assert set(res["readers"]) == set(SA.READERS) and set(res["accumulation"]) == set(SA.POLICIES)
    assert "NOT VALID: dry run" in md.read_text() and "Gate:" in md.read_text()
    row = json.loads((md.parent / "items.jsonl").read_text().splitlines()[0])
    assert set(row) == {"id", "patient_id", "no", "gold", "doc_sha", "unans_sha", "payload_sha", "unans_info"}
    items = SA.load_items(SA.load_ident(md.parent))
    assert SA.repro_ids(items) == SA.repro_ids(items) and len(SA.repro_ids(items)) <= SA.REPRO_N


def test_guards(tmp_path):
    run = SA.cmd_init(argparse.Namespace(bench=SA.CI.tiny_bench(tmp_path / "bench.json"), dry_run=True, out_root=tmp_path / "runs"))
    with pytest.raises(SystemExit, match="--reader must be one of"):
        SA.cmd_answer(argparse.Namespace(run_dir=run, reader="qwen2.5-14b-awq", model_path=None, awq_loader="autoawq"))
    items = run / "items.jsonl"
    rows = [json.loads(l) for l in items.read_text().splitlines()]
    rows[0]["unans_sha"] = "0" * 64
    items.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="do not match what this run was initialized with"):
        SA.cmd_answer(argparse.Namespace(run_dir=run, reader="qwen2.5-7b", model_path=None, awq_loader="autoawq"))
