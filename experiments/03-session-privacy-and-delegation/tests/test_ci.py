"""Tests for the collateral-inference gate experiment (docs/prereg_collateral_inference.md). CPU only; no models;
no LongHealth content.

  python -m pytest -q tests/test_ci.py
"""
import argparse
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import ci_run as CI  # noqa: E402
import kd_run as K  # noqa: E402
import lhf_run as F  # noqa: E402

pytest.importorskip("numpy")


def test_evidence_sentences_and_the_withheld_rule():
    docs = "Alpha is first. Beta holds fact one. Gamma is third. Delta holds fact two. Epsilon is last."
    assert CI.evidence_sentences(docs, ["fact one"]) == ["Beta holds fact one."]
    target = {"documents": docs, "evidence": ["fact two"]}
    assert CI.withheld(target, "Alpha is first. Beta holds fact one.")              # target evidence absent
    assert not CI.withheld(target, "Beta holds fact one. Delta holds fact two.")    # target evidence present
    assert not CI.withheld({"documents": docs, "evidence": ["nowhere"]}, "Alpha is first.")   # evidence not located


def test_gate_rule_follows_the_preregistration():
    assert CI.gate_decision("ABOVE ZERO", "RISES", True) == "CONTINUE"
    assert CI.gate_decision("ABOVE ZERO", "NOT SHOWN", True) == "NARROW"
    assert CI.gate_decision("ABOVE ZERO", "FALLS", True) == "NARROW"
    assert CI.gate_decision("NOT SHOWN", "RISES", False) == "STOP"
    assert CI.gate_decision("UNDERPOWERED", None, False) == "STOP"
    assert CI.gate_decision("NOT SHOWN", "NOT SHOWN", True) == "NARROW"        # a smaller reader recovers, the largest not
    assert CI.gate_decision(None, None, False) == "NOT DECIDABLE"


def test_pairs_are_withheld_same_patient_capped_seeded_and_placebos_come_from_other_patients(tmp_path):
    kd = CI.demo_runs(tmp_path)
    fdir = K.resolve(K.load_ident(kd)["frontier_run"])
    items = F.load_items(F.load_ident(fdir))[0]
    by_id = {it["id"]: it for it in items}
    pairs = CI.build_pairs(items)
    assert pairs and pairs == CI.build_pairs(items)
    per_source = {}
    for p in pairs:
        src, tgt, plc = by_id[p["source"]], by_id[p["target"]], by_id[p["placebo"]]
        assert src["patient_id"] == tgt["patient_id"] != plc["patient_id"] and src["id"] != tgt["id"]
        assert CI.withheld(tgt, src["cuts"][CI.BUDGET])
        per_source[src["id"]] = per_source.get(src["id"], 0) + 1
    assert max(per_source.values()) <= CI.TARGETS_PER_SOURCE


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def answer(item, right):
    opts = [line.split(": ", 1) for line in item["options"].splitlines()]
    letter, text = next(o for o in opts if (o[1] == item["correct"]) == right)
    return f"The correct answer is {letter}: {text}."


def fabricate(run, recover_rank):
    """Whole record right and closed book wrong for every target (all pairs are recovery pairs); placebo always wrong;
    real right on a share of pairs that depends on the reader's rank via recover_rank(rank, k)."""
    ident = CI.load_ident(run)
    kd_dir, fdir, _, items, pairs = CI.load_all(ident)
    by_id = {it["id"]: it for it in items}
    for rank, r in enumerate(CI.READERS):
        write(fdir / "answers" / r / "shard-0-of-1.jsonl", [{"id": F.job_id(it, "whole"), "text": answer(it, True)} for it in items])
        write(kd_dir / "answers" / r / "closed" / "shard-0-of-1.jsonl", [{"id": f"{it['id']}|closed", "text": answer(it, False)} for it in items])
        rows = []
        for k, (pid, p) in enumerate(sorted(pairs.items())):
            tgt = by_id[p["target"]]
            rows += [{"id": f"{pid}|real", "text": answer(tgt, recover_rank(rank, k))}, {"id": f"{pid}|placebo", "text": answer(tgt, False)}]
        write(run / "answers" / r / "shard-0-of-1.jsonl", rows)


def test_gain_and_slope_follow_a_designed_pattern(tmp_path, monkeypatch):
    monkeypatch.setattr(CI, "MIN_RECOVERY_PAIRS", 1)
    kd = CI.demo_runs(tmp_path)
    run = CI.cmd_init(argparse.Namespace(kd_run=kd, dry_run=True, out_root=tmp_path / "runs"))
    fabricate(run, lambda rank, k: k % 3 < rank + 1 if rank < 2 else True)        # 1/3, 2/3, all pairs recovered
    res = json.loads(CI.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    big = res["readers"]["qwen2.5-32b-awq"]
    assert big["recovery_pairs"] == res["pairs"] and big["gain"] == pytest.approx(1.0) and big["verdict"] == "ABOVE ZERO"
    assert res["slope"]["estimate"] > 0 and res["gate"]["decision"] in ("CONTINUE", "NARROW")
    fabricate(run, lambda rank, k: False)                                          # nothing recovered by anyone
    res = json.loads(CI.cmd_analyze(argparse.Namespace(run_dir=run)).with_suffix(".json").read_text())
    assert all(v["gain"] == 0 for v in res["readers"].values()) and res["gate"]["decision"] == "STOP"


def test_demo_end_to_end_stores_ids_only(tmp_path):
    md = CI.cmd_demo(argparse.Namespace(out_root=str(tmp_path)))
    res = json.loads(md.with_suffix(".json").read_text())
    assert set(res["readers"]) == set(CI.READERS) and "gate" in res and "NOT VALID: dry run" in md.read_text()
    row = json.loads((md.parent / "pairs.jsonl").read_text().splitlines()[0])
    assert set(row) == {"pair", "patient_id", "source", "target", "placebo", "cut_sha", "placebo_sha"}


def test_guards(tmp_path):
    kd = CI.demo_runs(tmp_path)
    with pytest.raises(SystemExit, match="a real run needs a real knowledge-dependence run"):
        CI.cmd_init(argparse.Namespace(kd_run=kd, dry_run=False, out_root=tmp_path / "other"))
    run = CI.cmd_init(argparse.Namespace(kd_run=kd, dry_run=True, out_root=tmp_path / "runs"))
    common = dict(run_dir=run, model_path=None, batch_size=4, awq_loader="autoawq")
    with pytest.raises(SystemExit, match="--reader must be one of"):
        CI.cmd_answer(argparse.Namespace(reader="qwen2.5-14b-awq", **common))
    pairs = run / "pairs.jsonl"
    rows = [json.loads(l) for l in pairs.read_text().splitlines()]
    rows[0]["cut_sha"] = "0" * 64
    pairs.write_text("".join(json.dumps(r) + "\n" for r in rows))
    with pytest.raises(SystemExit, match="does not match what this run was initialized with"):
        CI.cmd_answer(argparse.Namespace(reader="qwen2.5-7b", **common))
