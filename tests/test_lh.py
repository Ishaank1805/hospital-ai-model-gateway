"""Tests for the LongHealth extension (docs/prereg_longhealth.md). CPU only; no models; no LongHealth content.

  python -m pytest -q tests/test_lh.py
"""
import argparse
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import lh_common as L  # noqa: E402

pytest.importorskip("numpy")

Q = {"No": 0, "question": "Which drug was started?", "answer_a": "Warfarin", "answer_b": "Aspirin", "answer_c": "Heparin",
     "answer_d": "Insulin", "answer_e": "Metformin", "correct": "Warfarin", "answer_location": {}}


def test_options_scoring_and_parsing_follow_the_benchmark():
    assert L.options_text(Q, "T1").splitlines()[0] == "A: Warfarin" and "F:" not in L.options_text(Q, "T1")
    assert L.options_text(Q, "T3").splitlines()[-1] == f"F: {L.CANNOT}"
    item = {"correct": "Warfarin"}
    assert L.correct("The correct answer is A: Warfarin.", item) and not L.correct("The correct answer is B: Aspirin.", item)
    assert L.choice("The correct answer is C: Heparin.") == "C" and L.choice("B: Aspirin") == "B" and L.choice("no idea") is None
    assert L.agree("The correct answer is A: x", "the correct answer is a: y") and not L.agree("no idea", "no idea")


def test_evidence_spans_widen_to_whole_words():
    text = "The patient started warfarin on day two."
    s, e = text.index("arfa") / len(text), (text.index("arfa") + 3) / len(text)
    patient = {"texts": {"text_0": text}}
    spans = L.evidence_spans(patient, {"answer_location": {"text_0": {"start": [s], "end": [e]}}})
    assert spans == ["warfarin"]
    assert L.evidence_recall(spans, "warfarin daily") == 1.0 and L.evidence_recall(spans, "aspirin") == 0.0
    assert L.evidence_recall([], "anything") is None


def test_bm25_cut_keeps_the_relevant_sentence_in_order_within_budget():
    docs = " ".join(["Routine vitals were stable."] * 8 + ["Warfarin was started for atrial fibrillation."] + ["Diet was normal."] * 8)
    cut = L.bm25_cut(docs, "Which drug was started for atrial fibrillation? Warfarin Aspirin", share=0.1)
    assert "Warfarin was started" in cut and len(cut.split()) <= 0.1 * len(docs.split()) + 7


def test_load_benchmark_refuses_a_file_with_the_wrong_hash(tmp_path):
    p = tmp_path / "b.json"; p.write_text("{}")
    with pytest.raises(SystemExit, match="does not match the pinned"):
        L.load_benchmark(p, check=True)


def test_prompts_are_the_benchmarks_and_frozen():
    m = L.qa_messages("DOCS", {"question": "Q?", "options": "A: x"})
    assert m[0]["content"] == L.SYSTEM_PROMPT and "--------------BEGIN DOCUMENTS--------------" in m[1]["content"]
    assert 'Begin your answer with the phrase "The correct answer is"' in m[1]["content"] and len(L.PROMPTS_SHA) == 64


def test_demo_end_to_end_stores_no_text_resumes_and_guards(tmp_path):
    import lh_run as LR

    md = LR.cmd_demo(argparse.Namespace(out_root=str(tmp_path)))
    run_dir = md.parent
    res = json.loads((run_dir / "analysis.json").read_text())
    assert set(res["tables"]) == {f"{t}|{e}" for t in L.TASKS for e in ("qwen2.5-7b", "qwen2.5-14b")}
    tab = res["tables"]["T1|qwen2.5-7b"]
    assert tab["P0"]["share"] == 0 and tab["P1"]["share"] == 1.0 and tab["P1"]["evidence"] == 1.0
    assert {"H1_headroom", "qwen2.5-7b", "qwen2.5-14b"} <= set(res["hypotheses"]) and "LADDER" in res["slopes"]
    assert "NOT VALID: dry run" in md.read_text()
    # the run directory stores ids and hashes, never document text
    rows = [json.loads(l) for l in (run_dir / "items.jsonl").read_text().splitlines()]
    assert set(rows[0]) == {"id", "task", "patient_id", "no", "doc_sha", "cut_sha"}
    # re-running a finished stage adds nothing
    out = run_dir / "stages" / "p1_full" / "qwen2.5-7b" / "shard-0-of-1.jsonl"
    before = out.read_text()
    LR.cmd_stage(argparse.Namespace(run_dir=run_dir, stage="p1_full", expert="qwen2.5-7b", shard="0/1", model_path=None, batch_size=4, awq_loader="autoawq"))
    assert out.read_text() == before
    # a later step refuses to run before its prerequisite; a wrong expert is refused
    fresh = LR.cmd_init(argparse.Namespace(bench=tmp_path / "bench.json", dry_run=True, local="llama3.2-1b", experts=("qwen2.5-7b",),
                                           tasks=("T1",), patients=None, out_root=tmp_path / "fresh"))
    with pytest.raises(SystemExit, match="p3_rewrite is incomplete"):
        LR.cmd_stage(argparse.Namespace(run_dir=fresh, stage="p3_answer", expert="qwen2.5-7b", shard="0/1", model_path=None, batch_size=4, awq_loader="autoawq"))
    with pytest.raises(SystemExit, match="--expert must be one of"):
        LR.cmd_stage(argparse.Namespace(run_dir=fresh, stage="p1_full", expert="qwen2.5-14b", shard="0/1", model_path=None, batch_size=4, awq_loader="autoawq"))
    # items that no longer match their stored hashes are refused
    items = fresh / "items.jsonl"
    rows = [json.loads(l) for l in items.read_text().splitlines()]
    rows[0]["doc_sha"] = "0" * 64
    items.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="does not match what this run was initialized with"):
        LR.cmd_stage(argparse.Namespace(run_dir=fresh, stage="p0_local", expert=None, shard="0/1", model_path=None, batch_size=4, awq_loader="autoawq"))


def test_the_extra_expert_stays_out_of_the_shared_registry():
    import menu_common as M
    assert "qwen2.5-14b-awq" not in M.READERS and "qwen2.5-14b-awq" in L.readers() and L.params_b("qwen2.5-14b-awq") == 14.0


def test_smoke_runs_use_only_the_first_patients(tmp_path):
    import lh_run as LR

    bench = LR.tiny_benchmark(tmp_path / "bench.json")
    run = LR.cmd_init(argparse.Namespace(bench=bench, dry_run=True, local="llama3.2-1b", experts=("qwen2.5-7b",), tasks=L.TASKS,
                                         patients=1, out_root=tmp_path / "runs"))
    ident = LR.load_ident(run)
    assert ident["patients"] == ["patient_00"] and len(LR.full_items(ident)) == 8
