"""Tests for the delegation study (docs/prereg_delegation.md). CPU only; no models.

  python -m pytest -q tests/test_deleg.py
"""
import argparse
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import deleg_common as D  # noqa: E402
import selqa_common as C  # noqa: E402

pytest.importorskip("numpy")

NOTE = "The patient was started on warfarin for atrial fibrillation. Creatinine rose to 2.1 on day three. She was discharged home."


def spans(note):
    return [[s, e] for s, e, _ in C.split_sentences(note)]


def test_disclosure_counts_note_words_and_sentences_that_reach_the_cloud():
    assert D.disclosure(NOTE, spans(NOTE), "") == (0.0, 0.0)
    ws, ss = D.disclosure(NOTE, spans(NOTE), NOTE)
    assert ws == 1.0 and ss == 1.0
    ws, ss = D.disclosure(NOTE, spans(NOTE), "warfarin for atrial fibrillation")
    assert 0 < ws < 0.5 and ss == pytest.approx(1 / 3)
    # words the note does not contain disclose nothing
    assert D.disclosure(NOTE, spans(NOTE), "unrelated words entirely") == (0.0, 0.0)


def test_subquestions_are_parsed_capped_and_fall_back_to_the_question():
    text = "1. What anticoagulant was started?\n2) What was the creatinine?\n- When was she discharged?\nQ4: Any allergies?"
    qs, fb = D.parse_subquestions(text, "orig?")
    assert qs == ["What anticoagulant was started?", "What was the creatinine?", "When was she discharged?"] and not fb
    assert D.parse_subquestions("   \n  ", "What happened?") == (["What happened?"], True)
    assert D.parse_subquestions("Same question here?\nsame question here?", "x")[0] == ["Same question here?"]


def test_p4_payload_shows_subquestions_but_only_local_answers_count_as_disclosure():
    payload = D.p4_payload(["What drug?", "What dose?"], ["warfarin", "not stated"])
    assert "What drug? warfarin" in payload and payload.startswith("Facts from the patient's record:")
    assert D.p4_disclosed(["warfarin", "not stated"]) == "warfarin\nnot stated"


def test_escalation_fires_only_on_disagreement():
    assert D.escalate("warfarin 5 mg daily", "aspirin") is True
    assert D.escalate("warfarin 5 mg daily", "warfarin 5 mg daily") is False


def test_prompts_are_frozen_by_hash():
    assert len(D.PROMPTS_SHA) == 64 and D.PLAN_SYSTEM in D.plan_messages("q")[0]["content"]
    assert "Patient record:\nN" in D.execute_messages("N", "q")[1]["content"]


def test_demo_end_to_end_resumes_and_guards_order(tmp_path):
    import deleg_run as DR

    md = DR.cmd_demo(argparse.Namespace(out_root=str(tmp_path)))
    run_dir = md.parent
    res = json.loads((run_dir / "analysis.json").read_text())
    assert res["remotes"] == ["qwen2.5-7b", "qwen2.5-14b"] and res["h2_verdict"] in ("FLAT", "RISES", "NOT SHOWN FLAT")
    assert res["h1_verdict"] in ("HOLDS", "NOT SHOWN")
    for r in res["remotes"]:
        assert set(res["test"][r]) == set(D.POLICIES)
        assert res["test"][r]["P1"]["drop"] == 0 and res["test"][r]["P1"]["word_share"] == 1.0
        assert res["test"][r]["P0"]["word_share"] == 0.0
        assert set(res["certificates"][r]) == set(D.CLOUD_POLICIES_TESTED)
    assert "NOT VALID: dry run" in md.read_text()
    # re-running a finished stage does nothing new
    out = run_dir / "stages" / "p4_plan" / "qwen2.5-7b" / "shard-0-of-1.jsonl"
    before = out.read_text()
    DR.cmd_stage(argparse.Namespace(run_dir=run_dir, stage="p4_plan", remote="qwen2.5-7b", shard="0/1", model_path=None,
                                    batch_size=8, awq_loader="transformers"))
    assert out.read_text() == before
    # a later step refuses to run before its prerequisite, on a fresh run
    menu_dir = Path(json.loads((run_dir / "manifest.json").read_text())["identity"]["menu_run"])
    fresh = DR.cmd_init(argparse.Namespace(menu_run=menu_dir, lock=tmp_path / "menu" / "demo_lock.json", dry_run=True,
                                           local="llama3.2-1b", remotes=("qwen2.5-7b",), calibration=5, test=5, out_root=tmp_path / "fresh"))
    with pytest.raises(SystemExit, match="p3_rewrite is incomplete"):
        DR.cmd_stage(argparse.Namespace(run_dir=fresh, stage="p3_answer", remote="qwen2.5-7b", shard="0/1", model_path=None,
                                        batch_size=8, awq_loader="transformers"))
    with pytest.raises(SystemExit, match="--remote must be one of"):
        DR.cmd_stage(argparse.Namespace(run_dir=fresh, stage="p4_plan", remote="qwen2.5-14b", shard="0/1", model_path=None,
                                        batch_size=8, awq_loader="transformers"))
    # sharded output covers every job exactly once
    for shard in ("0/2", "1/2"):
        DR.cmd_stage(argparse.Namespace(run_dir=fresh, stage="p0_local", remote=None, shard=shard, model_path=None,
                                        batch_size=8, awq_loader="transformers"))
    ids = [json.loads(l)["id"] for p in (fresh / "stages" / "p0_local" / "llama3.2-1b").glob("shard-*.jsonl") for l in p.read_text().splitlines()]
    assert len(ids) == len(set(ids)) == len(C.read_jsonl(fresh / "items.jsonl"))


def test_init_refuses_a_different_set_lock(tmp_path):
    import deleg_run as DR
    import menu_run as R

    menu_dir = R.cmd_demo(argparse.Namespace(out_root=str(tmp_path / "menu"))).parent
    lock = json.loads((tmp_path / "menu" / "demo_lock.json").read_text())
    lock["note"] = "edited"
    other = tmp_path / "other_lock.json"; other.write_text(json.dumps(lock))
    with pytest.raises(SystemExit, match="different set lock"):
        DR.cmd_init(argparse.Namespace(menu_run=menu_dir, lock=other, dry_run=False, local="llama3.2-1b",
                                       remotes=("qwen2.5-7b",), calibration=5, test=5, out_root=tmp_path / "runs"))


def test_hosted_models_are_refused_as_readers():
    with pytest.raises(SystemExit, match="not an open reader"):
        D.make_chat("gpt-oss-120b", True)
