"""Tests for the retraining study (docs/prereg_retrain_wide.md). CPU only; nothing is trained.

  python -m pytest -q tests/test_retrain.py
"""
import collections
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "tests"))
import selqa_common as C  # noqa: E402
from test_calib import TASKS, make_rows, synthetic_records, write_lock_fixture  # noqa: E402

pytest.importorskip("numpy")


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture
def wide_world(tmp_path, monkeypatch):
    """Original train/val/test files, fresh sets with a lock, and a source pool spread across IDs."""
    import retrain_build_sets as W

    write_lock_fixture(tmp_path, monkeypatch, make_rows(30000, 150), [])
    train = make_rows(100, 60)
    for i, r in enumerate(train):  # a 50/25/25 task mix, unlike the test sets, to check it is followed
        r["task"] = TASKS[0] if i % 2 == 0 else TASKS[1 + (i // 2) % 2]
    monkeypatch.setattr(W, "ORIGINAL_TRAIN", write(tmp_path / "orig_train.jsonl", train))
    monkeypatch.setattr(W, "ORIGINAL_VAL", write(tmp_path / "orig_val.jsonl", make_rows(1000, 20)))
    monkeypatch.setattr(C, "DEFAULT_DATA", write(tmp_path / "orig_test.jsonl", make_rows(2000, 30)))
    fresh_ids = {r["patient_id"] for p in ("fresh_calibration.jsonl", "fresh_test.jsonl")
                 for r in C.read_jsonl(tmp_path / p)}
    pool = make_rows(100, 60) + make_rows(1000, 20) + make_rows(2000, 30) + make_rows(30000, 150) \
        + make_rows(5000, 200) + make_rows(90000, 200) + make_rows(150000, 200)
    return {"W": W, "pool": write(tmp_path / "pool.jsonl", pool), "fresh_ids": fresh_ids, "tmp": tmp_path,
            "lock": tmp_path / "wide_sets.lock.json"}


def build_wide(world, n_train=120, n_val=24):
    W, tmp = world["W"], world["tmp"]
    return W.main(["file", "--input", str(world["pool"]), "--unpinned", "--n-train", str(n_train), "--n-val", str(n_val),
                   "--prefix", str(tmp / "wide_"), "--lock", "--lock-path", str(world["lock"])])


def test_wide_sets_exclude_every_evaluation_patient_and_follow_the_training_mix(wide_world):
    assert build_wide(wide_world) == 0
    tmp = wide_world["tmp"]
    train, val = C.read_jsonl(tmp / "wide_train.jsonl"), C.read_jsonl(tmp / "wide_val.jsonl")
    ids = {r["patient_id"] for r in train + val}
    assert len(train) == 120 and len(val) == 24 and len(ids) == 144
    excluded = {str(i) for i in list(range(100, 160)) + list(range(1000, 1020)) + list(range(2000, 2030))}
    assert not ids & excluded and not ids & wide_world["fresh_ids"]
    assert collections.Counter(r["task"] for r in train) == {TASKS[0]: 60, TASKS[1]: 30, TASKS[2]: 30}
    bands = {C.id_band(i) for i in ids}
    assert len(bands) >= 3  # drawn from across the dataset, not one slice
    lock = json.loads(wide_world["lock"].read_text())
    assert lock["sets"]["train"]["sha256"] == C.sha256_file(tmp / "wide_train.jsonl")
    with pytest.raises(SystemExit, match="never overwritten"):
        build_wide(wide_world)


def test_training_wrapper_dry_run_writes_a_lock_and_refuses_to_repeat(wide_world, monkeypatch, tmp_path):
    import retrain_selector as T

    assert build_wide(wide_world) == 0
    monkeypatch.setattr(C, "WIDE_LOCK", wide_world["lock"])
    lock, out = tmp_path / "selector_checkpoint_wide.lock.json", tmp_path / "ckpt_wide"
    argv = ["--variant", "wide", "--output-dir", str(out), "--dry-run", "--lock-path", str(lock)]
    assert T.main(argv) == 0
    record = json.loads(lock.read_text())
    assert record["weights_sha256"]["model.safetensors"] == C.sha256_file(out / "model.safetensors")
    assert record["hyperparameters"] == {"epochs": 5, "batch_size": 16, "lr": 3e-5, "pos_weight": 2.5}
    assert record["data"]["train"]["sha256"] == json.loads(wide_world["lock"].read_text())["sets"]["train"]["sha256"]
    with pytest.raises(SystemExit, match="already trained"):
        T.main(argv)
    lock.unlink()
    with pytest.raises(SystemExit, match="not empty"):
        T.main(argv)
    with pytest.raises(SystemExit, match="outside the repository"):
        T.main(["--variant", "wide", "--output-dir", str(ROOT / "ckpt_inside"), "--dry-run", "--lock-path", str(lock)])


def test_retrained_checkpoint_must_match_its_lock(tmp_path, monkeypatch):
    import selqa_run

    ckpt = tmp_path / "ckpt"
    ckpt.mkdir()
    (ckpt / "model.safetensors").write_bytes(b"trained weights")
    lock = tmp_path / "selector_checkpoint_wide.lock.json"
    monkeypatch.setattr(C, "selector_lock_path", lambda variant: lock)
    with pytest.raises(SystemExit, match="missing"):
        selqa_run.check_selector_checkpoint(ckpt, False, "wide")
    lock.write_text(json.dumps({"weights_sha256": {"model.safetensors": C.sha256_file(ckpt / "model.safetensors")}}))
    assert selqa_run.check_selector_checkpoint(ckpt, False, "wide")["matches_lock"] is True
    (ckpt / "model.safetensors").write_bytes(b"other weights")
    with pytest.raises(SystemExit, match="not the wide selector"):
        selqa_run.check_selector_checkpoint(ckpt, False, "wide")


def test_compare_pairs_two_runs_and_withholds_on_dry_runs(tmp_path):
    import retrain_compare as RC
    import selqa_run

    data = write(tmp_path / "data.jsonl", synthetic_records(40000, 12))
    tuned = tmp_path / "laya.json"
    tuned.write_text(json.dumps({"rows": [], "complete": True}))
    for variant in ("wide", "narrow"):
        assert selqa_run.main(["--dry-run", "--skip-laya", "--selector", variant, "--data", str(data),
                               "--out-root", str(tmp_path / "runs")]) == 0
    wide_dir = next(d for d in (tmp_path / "runs").iterdir() if d.name.endswith("-wide"))
    narrow_dir = next(d for d in (tmp_path / "runs").iterdir() if d.name.endswith("-narrow"))
    assert RC.main([str(wide_dir), str(narrow_dir), str(tmp_path / "cmp")]) == 0
    (md,) = (tmp_path / "cmp").glob("*.md")
    result = json.loads(md.with_suffix(".json").read_text())
    assert result["verdict"] == "WITHHELD" and any("dry run" in p for p in result["problems"])
    assert result["patients"] == 12 and result["full_note_identical"] == 1.0
    assert result["selector_a"] == "wide" and result["selector_b"] == "narrow"
    assert RC.main([str(wide_dir), str(wide_dir), str(tmp_path / "cmp2")]) == 0
    (md2,) = (tmp_path / "cmp2").glob("*.json")
    assert "both runs used the same selector" in json.loads(md2.read_text())["problems"]
