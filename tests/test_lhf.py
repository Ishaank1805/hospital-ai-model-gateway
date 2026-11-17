"""Tests for the LongHealth capability-tax confirmation (docs/prereg_longhealth_frontier.md). CPU only; no models;
no LongHealth content.

  python -m pytest -q tests/test_lhf.py
"""
import argparse
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import lh_common as L  # noqa: E402
import lhf_run as F  # noqa: E402

pytest.importorskip("numpy")


def init_demo(tmp_path, families=("qwen2.5",)):
    import lh_run as LR
    bench = LR.tiny_benchmark(tmp_path / "bench.json")
    return F.cmd_init(argparse.Namespace(bench=bench, dry_run=True, families=families, patients=None, out_root=tmp_path / "runs"))


def write_answers(run_dir, reader, correct_for):
    """correct_for(item, condition, order) -> bool; writes benchmark-format answers for every job of the reader."""
    ident = F.load_ident(run_dir)
    built = F.load_items(ident)
    out = run_dir / "answers" / reader; out.mkdir(parents=True, exist_ok=True)
    with open(out / "shard-0-of-1.jsonl", "w") as f:
        for order, items in built.items():
            for it in items:
                for c in F.conditions(reader, order):
                    opts = [line.split(": ", 1) for line in it["options"].splitlines()]
                    right = next(o for o in opts if o[1] == it["correct"])
                    wrong = next(o for o in opts if o[1] != it["correct"])
                    letter, text = right if correct_for(it, c, order) else wrong
                    f.write(json.dumps({"id": F.job_id(it, c), "text": f"The correct answer is {letter}: {text}."}) + "\n")


def test_verdict_holds_when_larger_readers_lose_more_from_cutting(tmp_path):
    run = init_demo(tmp_path)
    readers = F.FAMILIES["qwen2.5"]
    for rank, r in enumerate(readers):
        # every reader is right on the whole record; on cuts, larger readers fail on more patients
        write_answers(run, r, lambda it, c, o, rank=rank: c == "whole" or int(it["patient_id"][-2:]) * 2 + it["no"] >= rank)
    res = json.loads(F.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    fam = res["families"]["qwen2.5"]
    assert fam["slope"] > 0 and fam["verdict"] in ("HOLDS", "NOT SHOWN") and fam["primary"]
    assert res["readers"]["qwen2.5-32b-awq"]["loss_primary"]["mean"] > res["readers"]["qwen2.5-0.5b"]["loss_primary"]["mean"]


def test_verdict_reverses_when_smaller_readers_lose_more(tmp_path):
    run = init_demo(tmp_path)
    readers = F.FAMILIES["qwen2.5"]
    for rank, r in enumerate(readers):
        k = len(readers) - 1 - rank
        write_answers(run, r, lambda it, c, o, k=k: c == "whole" or int(it["patient_id"][-2:]) * 2 + it["no"] >= k)
    res = json.loads(F.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    assert res["families"]["qwen2.5"]["slope"] < 0


def test_necessary_disclosure_is_the_smallest_budget_within_two_points(tmp_path):
    run = init_demo(tmp_path)
    for r in F.FAMILIES["qwen2.5"]:
        write_answers(run, r, lambda it, c, o: c in ("whole", "0.5", "0.7"))
    res = json.loads(F.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    assert all(v["necessary_disclosure"] == 0.5 for v in res["readers"].values())


def test_robustness_orders_only_for_the_robustness_readers(tmp_path):
    assert F.conditions("qwen2.5-0.5b", 1) == [] and F.conditions("qwen2.5-7b", 2) == list(F.ROBUST_CONDITIONS)
    assert F.conditions("qwen2.5-0.5b", 0) == ["whole", "0.1", "0.2", "0.3", "0.5", "0.7"]
    run = init_demo(tmp_path)
    for r in F.FAMILIES["qwen2.5"]:
        write_answers(run, r, lambda it, c, o: True)
    res = json.loads(F.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    assert set(res["robustness"]) == set(F.ROBUST_READERS) and set(res["robustness"]["qwen2.5-7b"]) == {"0", "1", "2"}


def test_order_zero_matches_the_longhealth_study_items_and_nothing_is_stored_as_text(tmp_path):
    import lh_run as LR
    bench = json.loads(LR.tiny_benchmark(tmp_path / "b.json").read_text())
    built = F.build(bench)
    assert [it["documents"] for it in built[0]] == [it["documents"] for it in L.build_items(bench, ("T1",), L.SEED)]
    assert [it["documents"] for it in built[1]] != [it["documents"] for it in built[0]]
    run = init_demo(tmp_path)
    row = json.loads((run / "items.jsonl").read_text().splitlines()[0])
    assert set(row) == {"id", "patient_id", "no", "order", "doc_sha", "cut_sha"}


def test_tampered_items_and_unknown_readers_are_refused(tmp_path):
    run = init_demo(tmp_path)
    with pytest.raises(SystemExit, match="--reader must be one of"):
        F.cmd_answer(argparse.Namespace(run_dir=run, reader="llama3.1-8b", shard="0/1", model_path=None, batch_size=2, awq_loader="autoawq"))
    items = run / "items.jsonl"
    rows = [json.loads(l) for l in items.read_text().splitlines()]
    rows[0]["cut_sha"]["0.3"] = "0" * 64
    items.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="does not match what this run was initialized with"):
        F.cmd_answer(argparse.Namespace(run_dir=run, reader="qwen2.5-7b", shard="0/1", model_path=None, batch_size=2, awq_loader="autoawq"))


def test_gemma_stays_out_of_the_shared_registry_and_spearman_is_sane():
    import menu_common as M
    assert "gemma3-4b" not in M.READERS and "gemma3-4b" in F.all_readers() and F.params_b("gemma3-12b") == 12.2
    assert F.spearman([1, 2, 3], [0.1, 0.2, 0.3]) == pytest.approx(1.0) and F.spearman([1, 2, 3], [0.3, 0.2, 0.1]) == pytest.approx(-1.0)
    assert F.spearman([1, 2], [1, 2]) is None
