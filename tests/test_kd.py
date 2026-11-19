"""Tests for the knowledge-dependence first experiment (docs/prereg_knowledge_dependence.md). CPU only; no models;
no LongHealth content.

  python -m pytest -q tests/test_kd.py
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import kd_run as K  # noqa: E402
import lhf_run as F  # noqa: E402

pytest.importorskip("numpy")


def test_evidence_context_keeps_evidence_sentences_and_their_neighbours_in_order():
    docs = "Alpha is first. Beta is second. Gamma holds the answer. Delta is fourth. Epsilon is last."
    ctx, found = K.evidence_context(docs, ["holds the answer"])
    assert found and ctx == "Beta is second. Gamma holds the answer. Delta is fourth."
    assert K.evidence_context(docs, ["holds the answer"], neighbours=0)[0] == "Gamma holds the answer."
    assert K.evidence_context(docs, ["not in the record"]) == ("", False)
    ctx, _ = K.evidence_context(docs, ["Epsilon", "Alpha"])          # two spans, still document order
    assert ctx == "Alpha is first. Beta is second. Delta is fourth. Epsilon is last."


def test_letter_scores_are_normalized_and_the_gold_letter_is_found():
    out = K.normalize({"A": -1.0, "B": -2.0, "C": -3.0, "D": -4.0, "E": -5.0})
    assert sum(math.exp(v) for v in out.values()) == pytest.approx(1.0) and max(out, key=out.get) == "A"
    item = {"id": "x", "options": "A: Warfarin\nB: Aspirin\nC: Heparin", "correct": "Aspirin"}
    assert K.gold_letter(item) == "B"
    # regression test: options containing newlines within an option text
    multiline = {"id": "y", "options": "A: Chest CT <\nCT Abdomen <\nNeck CT\nB: Aspirin\nC: Heparin", "correct": "Chest CT <\nCT Abdomen <\nNeck CT"}
    assert K.gold_letter(multiline) == "A"
    multiline_target = {"id": "z", "options": "A: Chest CT <\nCT Abdomen\nB: Warfarin\nC: Heparin", "correct": "Heparin"}
    assert K.gold_letter(multiline_target) == "C"


def test_gate_rule_follows_the_preregistration():
    assert K.gate_decision("HOLDS", "NEGATIVE", "NOT SHOWN") == ("CONTINUE", True)
    assert K.gate_decision("HOLDS", "UNDERPOWERED", "ABOVE ZERO") == ("CONTINUE", True)
    assert K.gate_decision("HOLDS", "NOT SHOWN", "NOT SHOWN") == ("PILOT", False)
    assert K.gate_decision("HOLDS", "UNDERPOWERED", "BELOW ZERO") == ("PILOT", False)   # underpowered is not a signal
    assert K.gate_decision("INCONCLUSIVE", "NEGATIVE", "ABOVE ZERO")[0] == "PILOT"
    assert K.gate_decision("FAILS", "NEGATIVE", "ABOVE ZERO")[0] == "ABANDON"
    assert K.gate_decision(None, None, None)[0] == "NOT DECIDABLE"


def make_runs(tmp_path):
    fmd = F.cmd_demo(argparse.Namespace(out_root=str(tmp_path / "frontier")))
    run = K.cmd_init(argparse.Namespace(frontier_run=fmd.parent, dry_run=True, out_root=tmp_path / "runs"))
    return fmd.parent, run


def write_frontier(frontier_dir, reader, correct_for):
    """Fabricated confirmation answers: correct_for(item, condition) -> bool."""
    items = F.load_items(F.load_ident(frontier_dir))[0]
    out = frontier_dir / "answers" / reader / "shard-0-of-1.jsonl"
    with open(out, "w") as f:
        for it in items:
            opts = [line.split(": ", 1) for line in it["options"].splitlines()]
            right = next(o for o in opts if o[1] == it["correct"]); wrong = next(o for o in opts if o[1] != it["correct"])
            for c in F.conditions(reader, 0):
                letter, text = right if correct_for(it, c) else wrong
                f.write(json.dumps({"id": F.job_id(it, c), "text": f"The correct answer is {letter}: {text}."}) + "\n")


def fill_new_conditions(run):
    ident = K.load_ident(run)
    common = dict(run_dir=run, model_path=None, batch_size=4, awq_loader="autoawq")
    for r in ident["readers"]:
        K.cmd_answer(argparse.Namespace(reader=r, condition="closed", **common))
    for r in ident["score_readers"]:
        K.cmd_answer(argparse.Namespace(reader=r, condition="evidence", **common))
        K.cmd_score(argparse.Namespace(reader=r, **common))


def test_flip_slope_follows_a_designed_pattern_in_both_directions(tmp_path):
    frontier, run = make_runs(tmp_path)
    readers = F.FAMILIES["qwen2.5"]
    key = lambda it: int(it["patient_id"][-2:]) * 4 + it["no"]         # 0..11 over the tiny benchmark
    for rank, r in enumerate(readers):                                    # always right on the whole record;
        write_frontier(frontier, r, lambda it, c, rank=rank: c == "whole" or key(it) >= 2 * rank)   # larger readers flip more
    fill_new_conditions(run)
    res = json.loads(K.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    q = res["flip"]["qwen2.5"]
    assert q["estimate"] > 0 and q["primary"] and q["by_reader"]["qwen2.5-32b-awq"] > q["by_reader"]["qwen2.5-0.5b"]
    assert res["gate1"]["decision"] in ("CONTINUE", "PILOT")
    for rank, r in enumerate(readers):                                    # now smaller readers flip more
        write_frontier(frontier, r, lambda it, c, rank=rank: c == "whole" or key(it) >= 2 * (len(readers) - 1 - rank))
    res = json.loads(K.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    assert res["flip"]["qwen2.5"]["estimate"] < 0 and res["gate1"]["decision"] == "ABANDON"


def test_report_sections_power_check_and_stored_ids_only(tmp_path):
    _, run = make_runs(tmp_path)
    fill_new_conditions(run)
    md = K.cmd_analyze(argparse.Namespace(run_dir=run))
    res = json.loads(md.with_suffix(".json").read_text())
    assert set(res["closed"]) == set(K.load_ident(run)["readers"]) and res["power"]["minimum"] == K.POWER_MIN
    assert set(res["logprob"]) == set(K.load_ident(run)["score_readers"]) and "gemma3-12b" not in res["logprob"]
    assert res["evidence_coverage"]["found"] == res["evidence_coverage"]["items"]
    assert "NOT VALID: dry run" in md.read_text() and "Gate 1:" in md.read_text()
    row = json.loads((run / "items.jsonl").read_text().splitlines()[0])
    assert set(row) == {"id", "patient_id", "no", "doc_sha", "evidence_sha", "evidence_found", "evidence_words", "document_words"}


def test_guards(tmp_path):
    frontier, run = make_runs(tmp_path)
    with pytest.raises(SystemExit, match="a real run needs a real confirmation run"):
        K.cmd_init(argparse.Namespace(frontier_run=frontier, dry_run=False, out_root=tmp_path / "other"))
    common = dict(run_dir=run, model_path=None, batch_size=4, awq_loader="autoawq")
    with pytest.raises(SystemExit, match="--reader must be one of"):
        K.cmd_answer(argparse.Namespace(reader="qwen2.5-0.5b", condition="evidence", **common))   # evidence is for the five
    with pytest.raises(SystemExit, match="--reader must be one of"):
        K.cmd_score(argparse.Namespace(reader="llama3.2-1b", **common))
    items = run / "items.jsonl"
    rows = [json.loads(l) for l in items.read_text().splitlines()]
    rows[0]["evidence_sha"] = "0" * 64
    items.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="does not match what this run was initialized with"):
        K.cmd_answer(argparse.Namespace(reader="qwen2.5-7b", condition="closed", **common))


def test_resuming_a_finished_stage_adds_nothing(tmp_path):
    _, run = make_runs(tmp_path)
    common = dict(run_dir=run, model_path=None, batch_size=4, awq_loader="autoawq")
    K.cmd_score(argparse.Namespace(reader="qwen2.5-7b", **common))
    out = run / "scores" / "qwen2.5-7b" / "shard-0-of-1.jsonl"
    before = out.read_text()
    K.cmd_score(argparse.Namespace(reader="qwen2.5-7b", **common))
    assert out.read_text() == before and len(before.splitlines()) == 4 * len(K.load_items(K.load_ident(run))[1])
